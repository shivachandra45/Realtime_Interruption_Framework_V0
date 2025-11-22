import numpy as np
import queue
import torch

def transcribe_audio(model, audio_queue, transcription, stop_transcription, transcription_condition):
    """
    Transcribe audio progressively for the first 10 seconds, then reset and transcribe new segments.
    """
    audio_buffer = []  # Store audio data for the current transcription segment

    while not stop_transcription.is_set():
        try:

            # Get audio data from the queue
            audio_data = audio_queue.get(timeout=1.0)

            if(len(audio_buffer) < 10):
                audio_buffer.append(audio_data)
            else:
                audio_buffer.clear()
                audio_buffer.append(audio_data)


            # Concatenate the buffer for transcription
            audio_np = np.concatenate(audio_buffer, axis=0).flatten()

            # Start transcription
            result = model.transcribe(audio_np, fp16=torch.cuda.is_available())
            text = result['text'].strip()

            """
            if(len(audio_buffer) == 1):
                transcription.append(text)
            else:
                transcription.pop()
                transcription.append(text)

            # Notifying classification thread
            with transcription_condition:
                transcription_condition.notify()
            """


            with transcription_condition:
                if len(audio_buffer) == 1:
                    transcription.append(text)
                else:
                    if transcription:
                        transcription.pop()
                    transcription.append(text)
                transcription_condition.notify()




            print("\n" + "=" * 10 + " Transcription " + "=" * 10)
            print("\n".join(transcription))


        except queue.Empty:
            #sleep(0.1)
            continue
        except Exception as e:
            print(f"Error during transcription: {e}")
            #sleep(0.1)