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

# --- [최종 안정화 버전 v5] ---
async def pcm_silero_vad_processing_task(
    stream_id: str,
    pcm_queue: asyncio.Queue,
    session,
    whisper_model,
    translators_dict: Dict[str, Any],
    all_options: Dict,
    options_lock: asyncio.Lock
):
    logging.info(f"[{stream_id}] Silero VAD (v5 최종) 처리 태스크 시작됨.")
    
    vad_model, _ = load_silero_vad_model()
    if not vad_model: return

    VAD_FRAME_SAMPLES = 512
    VAD_FRAME_BYTES = VAD_FRAME_SAMPLES * 2
    
    speech_buffer = bytearray()
    silence_counter = 0

    min_audio_bytes = int(MIN_AUDIO_DURATION_S * SAMPLE_RATE * 2)

    try:
        while True:
            try:
                # [수정] 타임아웃을 더 길게 설정하여 보조 역할로만 사용
                pcm_chunk = await asyncio.wait_for(pcm_queue.get(), timeout=1.0)
                if pcm_chunk is None: break

                for i in range(0, len(pcm_chunk), VAD_FRAME_BYTES):
                    frame = pcm_chunk[i:i+VAD_FRAME_BYTES]
                    if len(frame) < VAD_FRAME_BYTES: continue

                    audio_float32 = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
                    audio_tensor = torch.from_numpy(audio_float32)
                    speech_prob = vad_model(audio_tensor, SAMPLE_RATE).item()

                    async with options_lock:
                        vad_params = all_options["vad_params"]
                    
                    threshold = vad_params.get("threshold", 0.5)
                    
                    # [핵심 로직 수정]
                    if speech_prob > threshold:
                        # 음성 감지: 버퍼에 추가하고 침묵 카운터 리셋
                        speech_buffer.extend(frame)
                        silence_counter = 0
                    elif len(speech_buffer) > 0:
                        # 침묵 감지 (하지만 이전에 음성이 있었던 경우에만 의미 있음)
                        speech_buffer.extend(frame)
                        silence_counter += 1
                        
                        min_silence_ms = vad_params.get("min_silence_duration_ms", 800)
                        # 한 프레임당 시간(ms) = (512 샘플 / 16000 샘플/초) * 1000 = 32ms
                        max_silence_frames = int(min_silence_ms / 32)
                        
                        if silence_counter > max_silence_frames:
                            # [수정] min_speech_duration_ms 파라미터도 여기서 고려
                            min_speech_ms = vad_params.get("min_speech_duration_ms", 250)
                            min_speech_bytes = int(min_speech_ms / 1000 * SAMPLE_RATE * 2)

                            # speech_buffer의 길이가 최소 발화 길이보다 길 때만 처리
                            if len(speech_buffer) > min_speech_bytes:
                                await process_speech_buffer(stream_id, speech_buffer, min_audio_bytes, session, whisper_model, all_options, options_lock, translators_dict)
                            else:
                                logging.info(f"[{stream_id}] 발화가 너무 짧아({len(speech_buffer)/SAMPLE_RATE/2:.2f}s) 무시 (min_speech_duration_ms 기준)")

                            # 처리 후 버퍼와 카운터 초기화
                            speech_buffer.clear()
                            silence_counter = 0
            
            except asyncio.TimeoutError:
                # 1초간 데이터가 없으면, 마지막 발화를 강제로 처리
                if len(speech_buffer) > 0:
                    logging.info(f"[{stream_id}] 데이터 수신 타임아웃, 발화 종료로 최종 처리.")
                    await process_speech_buffer(stream_id, speech_buffer, min_audio_bytes, session, whisper_model, all_options, options_lock, translators_dict)
                    speech_buffer.clear()
                    silence_counter = 0
                continue
    
    finally:
        if len(speech_buffer) > 0:
            logging.info(f"[{stream_id}] 스트림/태스크 종료, 남은 버퍼 최종 처리.")
            await process_speech_buffer(stream_id, speech_buffer, min_audio_bytes, session, whisper_model, all_options, options_lock, translators_dict)
        logging.info(f"[{stream_id}] VAD 태스크가 정상적으로 종료되었습니다.")

async def process_speech_buffer(stream_id, speech_buffer, min_audio_bytes, session, whisper_model, all_options, options_lock, translators_dict):
    if len(speech_buffer) < min_audio_bytes:
        logging.info(f"[{stream_id}] 오디오가 너무 짧아({len(speech_buffer)/SAMPLE_RATE/2:.2f}s) 무시합니다.")
        return

    logging.info(f"[{stream_id}] 발화 종료 감지. 전사 수행... ({len(speech_buffer)/SAMPLE_RATE/2:.2f}s)")
    audio_np = np.frombuffer(speech_buffer, dtype=np.int16).copy()
    
    async with options_lock:
        current_whisper_options = all_options["whisper_params"].copy()
    original_text = await whisper_model.transcribe(
        audio_np, None, current_whisper_options
    )

    if original_text:
        result_id = str(time.time())
        final_payload = {'type': 'final_result', 'original': original_text, 'id': result_id}
        if session.controller: await session.controller.send_json(final_payload)
        await session.broadcast_to_viewers_and_cache(final_payload)
        
        active_languages = session.config_data.get('languages', [])
        if active_languages:
            translation_tasks = [
                translate_and_send(lang, original_text, result_id, session, translators_dict)
                for lang in active_languages
            ]
            await asyncio.gather(*translation_tasks)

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