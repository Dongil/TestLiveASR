# audio_processing.py

import asyncio
import logging
import numpy as np
import subprocess
import time
from scipy.signal import butter, lfilter
import noisereduce as nr
from typing import Dict, Any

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

# VAD와 텍스트 버퍼를 사용하지 않는 새로운 PCM 처리 태스크
async def pcm_chunk_processing_direct_output_task(
    stream_id: str,
    pcm_queue: asyncio.Queue,
    session,
    whisper_model,
    translators_dict: Dict[str, Any],
    whisper_options: Dict,
    options_lock: asyncio.Lock
):
    """ VAD 없이 고정 청크로 전사하고, 결과를 즉시 클라이언트로 전송 및 번역합니다. """
    logging.info(f"[{stream_id}] 고정 청크 직접 출력 태스크 시작됨.")
    
    # 3초 분량의 오디오 청크 크기 (16000Hz * 16bit * 3s)
    CHUNK_SIZE_BYTES = SAMPLE_RATE * 2 * 3
    pcm_buffer = bytearray()

    try:
        while True:
            pcm_chunk = await pcm_queue.get()
            pcm_buffer.extend(pcm_chunk)

            if len(pcm_buffer) >= CHUNK_SIZE_BYTES:
                current_chunk_bytes = pcm_buffer[:CHUNK_SIZE_BYTES]
                pcm_buffer = pcm_buffer[CHUNK_SIZE_BYTES:]

                audio_np = np.frombuffer(current_chunk_bytes, dtype=np.int16).copy()

                async with options_lock:
                    current_transcribe_options = whisper_options.copy()

                # 텍스트 버퍼를 사용하지 않으므로 previous_text는 항상 None입니다.
                original_text = await whisper_model.transcribe(
                    audio_np,
                    previous_text=None,
                    options=current_transcribe_options
                )

                if not original_text:
                    continue

                # --- 전사 결과를 즉시 final_result로 전송 ---
                result_id = str(time.time())
                final_payload = {'type': 'final_result', 'original': original_text, 'id': result_id}
                
                # 컨트롤러와 뷰어에게 동시 전송
                if session.controller:
                    await session.controller.send_json(final_payload)
                await session.broadcast_to_viewers_and_cache(final_payload)
                logging.info(f"[{stream_id}] 전사 결과 전송: '{original_text}'")

                # --- 이어서 바로 번역 작업 수행 ---
                active_languages = session.config_data.get('languages', [])

                # [수정] 전역 TRANSLATORS 대신 주입받은 translators_dict 를 사용합니다.
                translator = translators_dict.get(session.translation_engine)

                if active_languages and translator:
                    logging.info(f"[{stream_id}] '{session.translation_engine}' 엔진으로 번역 수행.")
                    
                    async def translate_and_send(lang):
                        try:
                            translated_text = await translator.translate(original_text, lang)
                            trans_payload = {'type': 'translation_result', 'original_id': result_id, 'lang': lang, 'text': translated_text}
                            if session.controller:
                                await session.controller.send_json(trans_payload)
                            await session.broadcast_to_viewers_and_cache(trans_payload)
                        except Exception as e:
                            logging.error(f"[{stream_id}] '{lang}' 번역 중 오류: {e}")

                    translation_tasks = [translate_and_send(lang) for lang in active_languages]
                    await asyncio.gather(*translation_tasks)

    except asyncio.CancelledError:
        logging.info(f"[{stream_id}] 고정 청크 직접 출력 태스크 취소됨.")
    except Exception as e:
        logging.error(f"[{stream_id}] 고정 청크 직접 출력 태스크에서 오류 발생:", exc_info=True)