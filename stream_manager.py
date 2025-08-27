# stream_manager.py

import asyncio
import logging
import json
import time
import os
from typing import List, Dict, Optional
from collections import deque
from fastapi import WebSocket, WebSocketDisconnect

from models import WhisperModel, TRANSLATORS
from audio_processing import create_ffmpeg_process, pcm_silero_vad_processing_task
from config import (
    SILENCE_THRESHOLD_S, TRANSLATION_ENGINE
)

class StreamSession:
    def __init__(self, stream_id: str, manager: 'StreamManager'):
        self.stream_id = stream_id; 
        self.manager = manager; 
        self.controller: Optional[WebSocket] = None
        self.viewers: List[WebSocket] = []; 
        self.background_tasks: List[asyncio.Task] = []
        # [수정] 세션별 설정값 저장 변수 추가 및 기본값으로 초기화
        self.silence_threshold = SILENCE_THRESHOLD_S
        self.translation_engine = TRANSLATION_ENGINE
        
        # [추가] Whisper 파라미터 저장을 위한 딕셔너리
        self.all_options: Dict = {}
        self.options_lock = asyncio.Lock()  # 옵션 딕셔너리 접근을 위한 잠금

        # [수정] 누락된 self.lock 추가
        self.lock = asyncio.Lock() # 텍스트 버퍼 및 번역 로직 보호를 위한 잠금
        
        self.config_data: Dict = {'type': 'config', 'languages': []} 
        self.cache: deque = deque(maxlen=8); 
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.pcm_queue: Optional[asyncio.Queue] = None

        logging.info(f"[{stream_id}] 새로운 스트림 세션 생성됨.")
    
    # [수정] 비동기 함수로 변경하여 I/O 블로킹 방지
    async def _load_options_from_file(self):
        async with self.options_lock:
            options_path = f"uploads/{self.stream_id}.json"
            if os.path.exists(options_path):
                try:
                    with open(options_path, 'r', encoding='utf-8') as f:
                        self.all_options = json.load(f)
                    logging.info(f"[{self.stream_id}] 저장된 파라미터를 로드했습니다: {options_path}")
                except (json.JSONDecodeError, IOError) as e:
                    logging.error(f"[{self.stream_id}] 파라미터 파일 로드 실패: {e}, 기본값을 사용합니다.")
                    self.all_options = {}
            else:
                logging.info(f"[{self.stream_id}] 저장된 파라미터 파일이 없습니다. 기본값을 사용합니다.")

    # [수정] 비동기 함수로 변경하고 잠금 사용
    async def _save_options_to_file(self):
        async with self.options_lock:
            options_path = f"uploads/{self.stream_id}.json"
            try:
                # 비동기 파일 쓰기 (더 안전하지만, 여기서는 동기식으로도 충분)
                # import aiofiles
                # async with aiofiles.open(options_path, 'w', encoding='utf-8') as f:
                #     await f.write(json.dumps(self.whisper_options, ensure_ascii=False, indent=2))
                with open(options_path, 'w', encoding='utf-8') as f:
                    json.dump(self.all_options, f, ensure_ascii=False, indent=2)
                logging.info(f"[{self.stream_id}] 파라미터를 파일에 저장했습니다: {options_path}")
            except IOError as e:
                logging.error(f"[{self.stream_id}] 파라미터 파일 저장 실패: {e}")

    async def add_viewer(self, websocket: WebSocket):
        await websocket.accept(); 
        self.viewers.append(websocket)
        logging.info(f"[{self.stream_id}] 뷰어 연결됨. (총 {len(self.viewers)}명)")
        await websocket.send_json(self.config_data)
        for result in list(self.cache): 
            await websocket.send_json(result)

    def remove_viewer(self, websocket: WebSocket):
        self.viewers.remove(websocket)
        logging.info(f"[{self.stream_id}] 뷰어 연결 끊김. (남은 뷰어: {len(self.viewers)}명)")

    async def broadcast_to_viewers_and_cache(self, data: dict):
        broadcast_data = data  # 기본적으로는 받은 데이터 그대로 브로드캐스트
        if data.get('type') == 'config':
            self.config_data['languages'] = data.get('languages', [])
            self.cache.clear()
            # 뷰어에게는 언어 설정만 포함된 config_data를 보냄
            broadcast_data = self.config_data
        elif data.get('type') in ['final_result', 'translation_result']:
            self.cache.append(data)

        if self.viewers:
            # [핵심 수정] data -> broadcast_data 로 변경하여 올바른 데이터를 전송
            await asyncio.gather(*[ws.send_json(broadcast_data) for ws in self.viewers], return_exceptions=False)
            
    async def _reset_processing_tasks(self, whisper_model: WhisperModel):
        logging.info(f"[{self.stream_id}] FFmpeg 및 처리 태스크를 초기화/재설정합니다...")
        for task in self.background_tasks:
            if not task.done(): 
                task.cancel()
        await asyncio.gather(*self.background_tasks, return_exceptions=True)
        self.background_tasks.clear()

        if self.proc and self.proc.returncode is None:
            if self.proc.stdin and not self.proc.stdin.is_closing(): 
                self.proc.stdin.close()
            await self.proc.wait()
        
        self.pcm_queue = asyncio.Queue();  
        self.proc = await create_ffmpeg_process(self.stream_id)

        tasks = [
            pcm_silero_vad_processing_task(
                self.stream_id, 
                self.pcm_queue, 
                self,
                whisper_model,
                TRANSLATORS, 
                self.all_options,
                self.options_lock
            ),
            self._read_stdout(self.proc, self.pcm_queue),
            self._read_stderr(self.proc)
        ]
        self.background_tasks = [asyncio.create_task(t) for t in tasks]
        logging.info(f"[{self.stream_id}] {len(self.background_tasks)}개의 새로운 백그라운드 태스크 시작 완료.")
    
    async def set_controller(self, websocket: WebSocket, whisper_model: WhisperModel):
        self.controller = websocket

        # [수정] 컨트롤러 연결 시점에 파일에서 최신 옵션 로드
        await self._load_options_from_file()
        
        # 파일에서 로드한 옵션이 없다면 (비어있다면) 모델의 기본값으로 채움
        async with self.options_lock:
            # [수정] 기본 파라미터 설정 로직
            if not self.all_options.get("whisper_params") or not self.all_options.get("vad_params"):
                # VAD 또는 Whisper 파라미터가 없으면 기본값으로 채움
                self.all_options["whisper_params"] = whisper_model.transcribe_options.copy()
                self.all_options["vad_params"] = {
                    "threshold": 0.5,
                    "min_speech_duration_ms": 250,
                    "max_speech_duration_s": 30,
                    "min_silence_duration_ms": 800, # UI 슬라이더와 연동될 값
                    "window_size_samples": 1024,
                    "speech_pad_ms": 200
                }
                logging.info(f"[{self.stream_id}] VAD/Whisper 기본 파라미터를 적용합니다.")
        
        try:
            # [수정] 초기 설정 전송 시 all_options 전체를 보냄
            initial_settings = {
                "type": "session_init",
                "settings": {
                    "params": self.all_options,
                    "translation_engine": self.translation_engine
                }
            }
            await websocket.send_json(initial_settings)
            logging.info(f"[{self.stream_id}] 컨트롤러에게 초기 설정 전송 완료.")
        except WebSocketDisconnect:
            logging.warning(f"[{self.stream_id}] 초기 설정 전송 중 컨트롤러 연결 끊김.")
            self.controller = None
            return
        
        try:
            logging.info(f"[{self.stream_id}] 컨트롤러 루프 시작. 메시지 대기 중...")
            while True:
                message = await websocket.receive()
                if 'text' in message:
                    data = json.loads(message['text'])
                    logging.info(f"[{self.stream_id}] 컨트롤러로부터 텍스트 메시지 수신: {data}")
                    
                    if data.get('type') == 'stream_start':
                        logging.info(f"[{self.stream_id}] 컨트롤러로부터 스트림 시작 요청 수신.")
                        await self._reset_processing_tasks(whisper_model)
                    elif data.get('type') == 'tuning':   # 'tuning' 타입 메시지 처리 로직
                        params_to_update = data.get('params', {})
                        # [수정] 잠금을 사용하여 안전하게 업데이트
                        async with self.options_lock:
                            # [수정] deep update 로직
                            if "vad_params" in params_to_update:
                                self.all_options["vad_params"].update(params_to_update["vad_params"])
                            if "whisper_params" in params_to_update:
                                self.all_options["whisper_params"].update(params_to_update["whisper_params"])
                        logging.info(f"[{self.stream_id}] Whisper 파라미터 업데이트됨: {params_to_update}")
                        await self._save_options_to_file() # 변경된 내용을 파일에 저장
                        await self.controller.send_json({"type": "tuning_ack", "status": "success", "message": "파라미터가 적용 및 저장되었습니다."})
                    elif data.get('type') == 'config':
                        # [수정] 'silence_threshold' 슬라이더 값을 VAD 파라미터에 반영
                        if 'silence_threshold_ms' in data:
                            new_silence_ms = data['silence_threshold_ms']
                            async with self.options_lock:
                                self.all_options["vad_params"]["min_silence_duration_ms"] = new_silence_ms
                            logging.info(f"[{self.stream_id}] 침묵 구간 업데이트: {data['silence_threshold_ms']}ms")
                            
                            # [핵심 추가] 변경된 값을 클라이언트에게 다시 보내 UI를 동기화
                            if self.controller:
                                await self.controller.send_json({
                                    "type": "param_update",
                                    "params": {
                                        "vad_params": {
                                            "min_silence_duration_ms": new_silence_ms
                                        }
                                    }
                                })

                        self.translation_engine = data.get('translation_engine', self.translation_engine)
                        lang_config_data = {'type': 'config', 'languages': data.get('languages', [])}                        
                        logging.info(f"[{self.stream_id}] 컨트롤러 설정 변경: 언어={lang_config_data['languages']}, 엔진='{self.translation_engine}'")
                        await self.broadcast_to_viewers_and_cache(lang_config_data)
                elif 'bytes' in message:
                    logging.debug(f"[{self.stream_id}] 컨트롤러로부터 {len(message['bytes'])} 바이트 수신.")
                    if self.proc and self.proc.stdin and not self.proc.stdin.is_closing():
                        self.proc.stdin.write(message['bytes']); 
                        await self.proc.stdin.drain()
                    else:
                        logging.warning(f"[{self.stream_id}] FFmpeg 프로세스가 준비되지 않아 오디오 데이터를 무시합니다.")

        except (WebSocketDisconnect, RuntimeError):
            logging.info(f"[{self.stream_id}] 컨트롤러 연결이 정상적으로 종료되었습니다.")
        except Exception as e:
            logging.error(f"[{self.stream_id}] 컨트롤러 루프에서 예상치 못한 오류 발생:", exc_info=True)
        finally:
            await self._cleanup()

    # [핵심 수정] _cleanup 메소드가 proc을 인자로 받지 않도록 수정
    async def _cleanup(self):
        logging.info(f"[{self.stream_id}] 세션 정리 시작...")
        for task in self.background_tasks:
            if not task.done(): task.cancel()
        
        if self.proc and self.proc.returncode is None:
            if self.proc.stdin and not self.proc.stdin.is_closing():
                self.proc.stdin.close()
            await self.proc.wait()
        
        await asyncio.gather(*self.background_tasks, return_exceptions=True)
        self.controller = None
        self.manager.remove_session_if_empty(self.stream_id)
        logging.info(f"[{self.stream_id}] 세션 정리 완료.")

    async def _read_stdout(self, proc, pcm_queue):
        logging.info(f"[{self.stream_id}] FFmpeg stdout 읽기 태스크 시작됨.")
        try:
            while True:
                pcm_chunk = await proc.stdout.read(4096)
                if not pcm_chunk:
                    logging.info(f"[{self.stream_id}] FFmpeg stdout 스트림 종료됨.")
                    break
                logging.debug(f"[{self.stream_id}] FFmpeg stdout에서 {len(pcm_chunk)} 바이트 읽음.")
                await pcm_queue.put(pcm_chunk)
        except asyncio.CancelledError:
            logging.info(f"[{self.stream_id}] FFmpeg stdout 읽기 태스크 취소됨.")
        except Exception as e:
            logging.error(f"[{self.stream_id}] FFmpeg stdout 읽기 태스크에서 오류 발생:", exc_info=True)

    async def _read_stderr(self, proc):
        logging.info(f"[{self.stream_id}] FFmpeg stderr 읽기 태스크 시작됨.")
        try:
            buffer = b''
            while True:
                chunk = await proc.stderr.read(128)
                if not chunk:
                    logging.info(f"[{self.stream_id}] FFmpeg stderr 스트림 종료됨.")
                    break
                buffer += chunk
                while b'\n' in buffer:
                    line, buffer = buffer.split(b'\n', 1)
                    logging.warning(f"[{self.stream_id}] FFmpeg: {line.decode(errors='ignore').strip()}")
        except asyncio.CancelledError:
            logging.info(f"[{self.stream_id}] FFmpeg stderr 읽기 태스크 취소됨.")
        except Exception as e:
            logging.error(f"[{self.stream_id}] FFmpeg stderr 읽기 태스크에서 오류 발생:", exc_info=True)


class StreamManager:
    def __init__(self):
        self.streams: Dict[str, StreamSession] = {}
        self.lock = asyncio.Lock()
    
    async def get_or_create_session(self, stream_id: str) -> StreamSession:
        async with self.lock:
            if stream_id not in self.streams:
                self.streams[stream_id] = StreamSession(stream_id, self)
            return self.streams[stream_id]

    def remove_session_if_empty(self, stream_id: str):
        if stream_id in self.streams:
            session = self.streams[stream_id]
            if not session.controller and not session.viewers:
                del self.streams[stream_id]
                logging.info(f"[{stream_id}] 컨트롤러와 뷰어가 모두 없어 세션을 제거합니다.")

stream_manager = StreamManager()