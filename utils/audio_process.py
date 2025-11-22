#import numpy as np
#import webrtcvad
from concurrent.futures import ThreadPoolExecutor

def reshape_audio_to_frames(audio_data, frame_size, sample_rate):
    """
    Reshapes a 1-second audio chunk into frames for batch VAD processing.
    Each frame is 10 ms, 20 ms, or 30 ms as required by WebRTC VAD.
    """
    num_samples_per_frame = int(sample_rate * (frame_size / 1000))  # Frame size in ms
    num_frames = len(audio_data) // num_samples_per_frame
    return audio_data[:num_frames * num_samples_per_frame].reshape(-1, num_samples_per_frame)


def is_speech_in_chunk(audio_data, sample_rate, vad, frame_size=10):
    """
    Determines if a 1-second audio chunk contains speech using parallel VAD analysis.
    Flags the chunk as speech if even one frame contains speech.
    """
    # Reshape the audio into 10 ms frames (or 20/30 ms as needed)
    frames = reshape_audio_to_frames(audio_data, frame_size, sample_rate)

    # Function to process a single frame
    def process_frame(frame):
        return vad.is_speech(frame.tobytes(), sample_rate)

    # Parallel processing of frames using ThreadPoolExecutor
    with ThreadPoolExecutor() as executor:
        results = list(executor.map(process_frame, frames))

    # If any frame contains speech, return True
    return any(results)


def audio_recording_callback(indata, frames, audio_time, status, audio_queue=None, vad=None, sample_rate=16000):
    """
    Callback to handle incoming audio data and queue it for processing only if speech is detected.
    """

    if status:
        print(f"Audio status: {status}")

    # Convert audio to 16-bit PCM format required for WebRTC VAD
    audio_data = (indata * 32767).astype("int16").flatten()

    # Check if the 1-second chunk contains speech
    if is_speech_in_chunk(audio_data, sample_rate, vad):
        audio_queue.put(indata.copy())  # Add raw audio to the queue for transcription
        print("\nSpeech detected, sending audio to the transcription queue.")
    else:
        print("\nSilence detected, skipping transcription.")

