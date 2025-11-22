from google.cloud import texttospeech
from google.oauth2 import service_account
import sounddevice as sd
import soundfile as sf
import os


# Path to the service account key inside the container
GCP_TTS_KEY_PATH = "/workspace/keys/gcp-tts.json"




def play_audio(file_path):
    """
    Plays the audio from the specified file.
    """
    try:
        audio_data, sample_rate = sf.read(file_path)
        sd.play(audio_data, samplerate=sample_rate)
        sd.wait()
    except Exception as e:
        print(f"Error during audio playback: {e}")





def _create_tts_client():
    """
    Create a TextToSpeechClient using the explicit service account JSON.
    This bypasses Application Default Credentials.
    """
    try:
        if not os.path.exists(GCP_TTS_KEY_PATH):
            print(f"[TTS] Credentials file not found at {GCP_TTS_KEY_PATH}")
            return None

        print(f"[TTS] Using credentials from: {GCP_TTS_KEY_PATH}")
        credentials = service_account.Credentials.from_service_account_file(GCP_TTS_KEY_PATH)
        client = texttospeech.TextToSpeechClient(credentials=credentials)
        return client
    except Exception as e:
        print(f"[TTS] Failed to create TTS client with explicit credentials: {e}")
        return None






def synthesize_speech(audio_text):
    """
    Synthesizes speech from text and saves it to a file.
    """
    try:

        output_file = "/workspace/thesisProject/output_audio/response.wav"

        # Initialize the TTS client
        client = _create_tts_client()
        if client is None:
            print("[TTS] No valid TTS client available. Skipping synthesis.")
            return None

        # Set up synthesis input
        input_text = texttospeech.SynthesisInput(text=audio_text)

        # Configure the voice
        voice = texttospeech.VoiceSelectionParams(
            language_code = "en-US",
            name = "en-US-Casual-K",
            ssml_gender= "MALE"
        )

        # Configure the audio output
        audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.LINEAR16)

        # Generate audio
        print("[TTS] Calling Google Cloud Text-to-Speech API...")
        response = client.synthesize_speech(input=input_text, voice=voice, audio_config=audio_config)

        # Save audio to a file
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "wb") as out:
            out.write(response.audio_content)
            print(f"Audio content written to {output_file}")

        return output_file

    except Exception as e:
        print(f"Error during speech synthesis: {e}")
        return None



