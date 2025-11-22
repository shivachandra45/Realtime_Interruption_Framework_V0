import whisper
import threading
import queue
import webrtcvad
import sounddevice as sd
from time import sleep
from functools import partial
import json
import pickle
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from transformers import DistilBertForSequenceClassification
import torch


from utils.transcribe import transcribe_audio
from utils.audio_process import audio_recording_callback
from utils.classify import classify_real_time
from utils.audio_output import synthesize_speech
from utils.audio_output import play_audio

def main():
    audio_queue = queue.Queue()  # Store audio data for processing
    transcription = []
    stop_transcription = threading.Event()  # Event to signal the transcription thread to stop
    stop_classification = threading.Event()  # Event to signal the classification thread to stop
    transcription_condition = threading.Condition() # creating a threading condition between transcribe_audio and classify_real_time

    print("Welcome!")
    print("The aim of this project is to improve the Human-Computer Interaction through interruption :)")
    print("All you need to do is speak. Wait! Let me get loaded.")
    print("Loading resources...")

    # File paths
    headlines_text_path = "/workspace/thesisProject/data/evaluation_data/headlines.json"
    headline_embeddings_path = "/workspace/thesisProject/data/evaluation_data/headline_embeddings.pkl"
    backchannel_wav_path = "/workspace/thesisProject/output_audio/backchannel_wav.wav"



    model1_path = "/workspace/thesisProject/models/lr1.5e-5_bs8_noep_20_dr_0.1_fz_0/best_model"
    model2_path = "/workspace/thesisProject/models/lr1.5e-5_bs8_noep_20_dr_0.2_fz_0/best_model"
    model3_path = "/workspace/thesisProject/models/lr2e-5_bs16_noep_20_dr_0.1_fz_0_interruptivebest/best_model"
    tokenizer_path = model1_path



    # Loading headline texts and IDs
    with open(headlines_text_path, "r", encoding="utf-8") as f:
        headlines_data = json.load(f)
    headlines = {entry["headline_id"]: entry["text"] for entry in headlines_data}

    # load FAISS + id map
    with open(headline_embeddings_path, "rb") as f:
        pk = pickle.load(f)
    faiss_index = faiss.deserialize_index(pk["faiss_index"])
    # REQUIRED: stable mapping from FAISS row -> headline_id
    if "headline_id_list" in pk:
        headline_id_list = pk["headline_id_list"]  # list aligned to index rows
    else:
        # Fallback (less safe): assume insertion order used to build the index
        headline_id_list = list(headlines.keys())


    # Initializing embedding model
    embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


    # Loading fine-tuned DistilBERT models and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_model(path):
        m = DistilBertForSequenceClassification.from_pretrained(path)
        m.to(device)
        m.eval()
        if device.type == "cuda":
            m.half()
        return m

    classification_models = [
        load_model(model1_path),
        load_model(model2_path),
        load_model(model3_path),
    ]

    #Loading whisper turbo model
    whisper_turbo = whisper.load_model("turbo")


    #starting transcription thread
    transcription_thread = threading.Thread(target=transcribe_audio, args=(whisper_turbo, audio_queue, transcription, stop_transcription, transcription_condition), daemon=True)
    transcription_thread.start()

    #starting classification thread
    classification_thread = threading.Thread(target=classify_real_time, args=(headlines, headline_id_list, faiss_index, embedding_model, tokenizer, classification_models, transcription, stop_classification, stop_transcription, transcription_condition, synthesize_speech, play_audio, backchannel_wav_path), daemon=True)
    classification_thread.start()

    # Recording parameters
    sample_rate = 16000  # Whisper models expect 16 kHz audio
    block_duration = int(0.5 * sample_rate)  # Number of frames in initial block

    # Initialize VAD
    vad = webrtcvad.Vad()
    vad.set_mode(2)  # Set aggressiveness mode (0-3). Higher is more aggressive.


    # Start the audio stream
    print("Starting audio recording. Press Ctrl+C to stop.")
    try:
        with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype='float32',
                callback=partial(audio_recording_callback, audio_queue=audio_queue, vad=vad),
                blocksize=block_duration
        ) as stream:
            while True:
                if stop_transcription.is_set():
                    print("\nExiting the audio stream.")
                    stream.stop() # Stop the audio stream explicitly
                    print("\nStopping audio recording...")
                    break # Exit the loop entirely
                sleep(0.1) # Keeping the main thread alive
    except KeyboardInterrupt:
        stop_transcription.set()  # Signal the transcription thread to stop
        stop_classification.set() # Signal the classification thread to stop
        transcription_thread.join()
        classification_thread.join() # Wait for thread to finish
        # print("\nFinal Transcription:")
        # print("\n".join(transcription))
    except Exception as e:
        print(f"Error during audio recording: {e}")
    else:
        if not stop_classification.is_set():
            stop_classification.wait() # Waiting until classification is finished
        transcription_thread.join()
        classification_thread.join()
        print("Yo successfully interrupted!")


if __name__ == "__main__":
    main()