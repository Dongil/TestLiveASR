# audio_processing.py

import asyncio
import logging
import numpy as np
import subprocess
import time
from scipy.signal import butter, lfilter
import noisereduce as nr
from typing import Dict, Any
import torch

# [추가] torch.jit 임포트
from torch.jit import script

from config import (    
    MIN_AUDIO_DURATION_S, SAMPLE_RATE, VAD_FRAME_MS
)

# --- 오디오 전처리 함수 ---
def band_pass_filter(data, lowcut=300, highcut=3400, sr=SAMPLE_RATE, order=5):
    nyquist = 0.5 * sr
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    y = lfilter(b, a, data)
    return y

def preprocess_audio(audio_np: np.ndarray) -> np.ndarray:
    audio_float32 = audio_np.astype(np.float32) / 32768.0
    try:
        reduced_noise_audio = nr.reduce_noise(y=audio_float32, sr=SAMPLE_RATE)
        filtered_audio = band_pass_filter(reduced_noise_audio, sr=SAMPLE_RATE)
        return filtered_audio.astype(np.float32)
    except Exception as e:
        logging.error(f"오디오 전처리 중 오류 발생: {e}, 원본 오디오 사용")
        return audio_float32

# --- FFmpeg 관련 함수 ---
async def create_ffmpeg_process(stream_id: str):
    command = ["ffmpeg", "-f", "webm", "-i", "-", "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    proc = await asyncio.create_subprocess_exec(
        *command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    logging.info(f"[{stream_id}] FFmpeg 프로세스 생성됨 (PID: {proc.pid}).")
    return proc

# --- [핵심 추가] Silero VAD 모델 로드 함수 ---
# 앱 시작 시 한 번만 호출되도록 나중에 main.py로 옮길 수도 있습니다.
# 지금은 편의상 여기에 둡니다.
def load_silero_vad_model(use_onnx=False):
    try:
        model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                      model='silero_vad',
                                      force_reload=False, # 이미 다운로드했다면 다시 받지 않음
                                      onnx=use_onnx)
        # JIT 컴파일을 통해 성능 향상
        model = script(model)
        logging.info("Silero VAD 모델 로드 및 JIT 컴파일 성공.")
        return model, utils
    except Exception as e:
        logging.error(f"Silero VAD 모델 로드 실패: {e}. 인터넷 연결을 확인하거나 PyTorch 설치를 확인하세요.")
        return None, None

# --- [최종 버전] 스트리밍 및 파일 처리를 모두 지원하는 VAD 태스크 ---
async def pcm_silero_vad_processing_task(
    stream_id: str,
    pcm_queue: asyncio.Queue,
    session,
    whisper_model,
    translators_dict: Dict[str, Any],
    all_options: Dict,
    options_lock: asyncio.Lock
):
    logging.info(f"[{stream_id}] Silero VAD (최종 버전) 처리 태스크 시작됨.")
    
    vad_model, _ = load_silero_vad_model()
    if not vad_model:
        return

    # VAD 모델이 요구하는 고정 프레임 크기
    VAD_FRAME_SAMPLES = 512
    VAD_FRAME_BYTES = VAD_FRAME_SAMPLES * 2

    pcm_buffer = bytearray()
    speech_buffer = bytearray()
    is_speaking = False
    silence_frames_count = 0

    min_audio_bytes = int(MIN_AUDIO_DURATION_S * SAMPLE_RATE * 2)

    try:
        while True:
            try:
                # [수정] 타임아웃을 사용하여 큐 대기
                # 파일의 경우 데이터가 빠르게 소진되고, 마이크의 경우 데이터가 없으면 타임아웃 발생
                pcm_chunk = await asyncio.wait_for(pcm_queue.get(), timeout=0.1)
                pcm_buffer.extend(pcm_chunk)
            except asyncio.TimeoutError:
                # 큐에 데이터가 0.1초 동안 없으면, 현재 말하고 있던 내용이 끝났을 가능성이 높음
                # 이 로직은 파일 재생이 끝났거나 마이크 입력이 잠시 멈췄을 때 speech_buffer를 처리하는 데 중요
                if is_speaking:
                    is_speaking = False # 강제로 발화 종료
                    # 처리 로직은 아래에서 공통으로 수행
                else:
                    # 말하는 중이 아니었고 데이터도 없으면 그냥 계속 대기
                    continue

            # pcm_buffer에 처리할 데이터가 있는 동안 계속 루프
            while len(pcm_buffer) >= VAD_FRAME_BYTES:
                frame_bytes = pcm_buffer[:VAD_FRAME_BYTES]
                pcm_buffer = pcm_buffer[VAD_FRAME_BYTES:]

                # VAD 모델 입력은 항상 512 샘플 (1024 바이트)
                audio_float32 = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                audio_tensor = torch.from_numpy(audio_float32)
                
                # JIT 컴파일된 모델은 CPU/GPU를 자동으로 처리
                speech_prob = vad_model(audio_tensor, SAMPLE_RATE).item()

                async with options_lock:
                    current_vad_params = all_options["vad_params"].copy()
                
                threshold = current_vad_params.get("threshold", 0.5)
                min_silence_ms = current_vad_params.get("min_silence_duration_ms", 800)
                max_silence_frames = int(min_silence_ms / 1000 * SAMPLE_RATE / VAD_FRAME_SAMPLES)

                if speech_prob > threshold and not is_speaking:
                    is_speaking = True
                    silence_frames_count = 0
                
                if is_speaking:
                    speech_buffer.extend(frame_bytes)
                    if speech_prob < threshold:
                        silence_frames_count += 1
                    else:
                        silence_frames_count = 0 # 음성이 다시 감지되면 카운터 초기화
                    
                    if silence_frames_count > max_silence_frames:
                        is_speaking = False

            # [핵심] is_speaking 상태가 False로 바뀌었을 때 (발화가 끝났을 때)만 전사 수행
            if not is_speaking and len(speech_buffer) > 0:
                if len(speech_buffer) > min_audio_bytes:
                    logging.info(f"[{stream_id}] 발화 종료. 전사 수행... ({len(speech_buffer)/SAMPLE_RATE/2:.2f}초)")
                    audio_np = np.frombuffer(speech_buffer, dtype=np.int16).copy()
                    
                    async with options_lock:
                        current_whisper_options = all_options["whisper_params"].copy()
                    original_text = await whisper_model.transcribe(
                        audio_np, None, current_whisper_options
                    )

                    if original_text:
                        # ... (이하 번역 및 결과 전송 로직은 동일)
                        result_id = str(time.time())
                        final_payload = {'type': 'final_result', 'original': original_text, 'id': result_id}
                        if session.controller: await session.controller.send_json(final_payload)
                        await session.broadcast_to_viewers_and_cache(final_payload)
                        # ... 번역 로직 ...
                        active_languages = session.config_data.get('languages', [])
                        translator = translators_dict.get(session.translation_engine)
                        if active_languages and translator:
                            translation_tasks = [
                                translate_and_send(lang, original_text, result_id, session, translators_dict)
                                for lang in active_languages
                            ]
                            await asyncio.gather(*translation_tasks)
                
                # 처리가 끝났으므로 speech_buffer를 반드시 비움
                speech_buffer.clear()

    except asyncio.CancelledError:
        logging.info(f"[{stream_id}] Silero VAD 처리 태스크 취소됨.")
    except Exception as e:
        logging.error(f"[{stream_id}] Silero VAD 처리 태스크에서 오류 발생:", exc_info=True)

# [추가] 번역 로직을 별도 함수로 분리하여 가독성 향상
async def translate_and_send(lang, text, original_id, session, translators_dict):
    try:
        translator = translators_dict.get(session.translation_engine)
        if not translator: return

        translated = await translator.translate(text, lang)
        payload = {'type': 'translation_result', 'original_id': original_id, 'lang': lang, 'text': translated}
        if session.controller:
            await session.controller.send_json(payload)
        await session.broadcast_to_viewers_and_cache(payload)
    except Exception as e:
        logging.error(f"[{session.stream_id}] '{lang}' 번역 중 오류: {e}")