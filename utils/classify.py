import numpy as np
import torch
import torch.nn.functional as F






def classify_real_time(headlines, headline_id_list, faiss_index, embedding_model, tokenizer, classification_models, transcription,
                       stop_classification, stop_transcription, transcription_condition, tts_callback, play_callback, backchannel_wav_path, top_k=1, disagree_threshold=0.17, agree_threshold=0.25, discuss_threshold=0.50, discuss_needed_streak=10):
    """
    Performing real-time classification on transcribed speech.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Using device: {device}")
    print(f"[INIT] Loaded {len(classification_models)} classification models for ensemble.\n")

    for model in classification_models:
        model.to(device)
        model.eval()

    discuss_streak = 0  # counts cycles where all 3 have best p2 >= 0.5

    print("\n[CLASSIFY] Real-time classification loop started.\n")

    while not stop_classification.is_set():
        # Wait for new transcription update (or timeout to re-check stop flags)
        with transcription_condition:
            transcription_condition.wait(timeout = 1.0)  # Wait until notified by transcription thread

        if stop_classification.is_set():
            break

        # Checking if transcription list is empty (Just a precaution)
        if len(transcription) == 0:
            continue

        # Combine the transcription into one string and clean it
        latest_transcription = " ".join(transcription).strip().lower()

        #print(f"Transcribed Text: {transcribed_text}")
        # Generate embedding for the transcription and normalize it.
        #embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        try:
            transcribed_embedding = embedding_model.encode([latest_transcription], batch_size=1, normalize_embeddings=True)
        except Exception as e:
            print(f"[classify] Embedding failed: {e}")
            continue


        # Performing FAISS Search for Top 5 Similar Headline (IP -> cosine similarity)
        print("\nPerforming FAISS search...")
        sims, rows = faiss_index.search(np.asarray(transcribed_embedding, dtype="float32"), top_k)


        sims = sims[0] # cosine sims
        rows = rows[0] # FAISS row ids


        # Filtering by similarity >= 0.4
        similarity_cutoff = 0.40
        valid_mask = sims >= similarity_cutoff
        if not np.any(valid_mask):
            print("\nNo headlines found with a similarity score >= 0.4. Skipping classification.")
            continue


        candidate_rows = rows[valid_mask]
        candidate_sims = sims[valid_mask]

        print(f"\n[FAISS] {len(candidate_rows)} candidate headlines after filtering (sim >= {similarity_cutoff:.2f}):")
        for sim, row in zip(candidate_sims, candidate_rows):
            headline_id = headline_id_list[row]
            headline_text = headlines.get(headline_id, "")
            snippet = (headline_text[:80] + "...") if len(headline_text) > 150 else headline_text
            print(f"        sim={sim:.3f}, row={row}, id={headline_id}, text=\"{snippet}\"")

        #Preparing combined texts
        combined_texts = []
        for row in candidate_rows:
            headline_id = headline_id_list[row]
            headline_text = headlines.get(headline_id, "")
            combined_texts.append(f"{headline_text.lower()} [SEP] {latest_transcription}")




        # Tokenizing
        inputs = tokenizer(combined_texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)



        # Forward pass for each model
        per_model_probs = []
        t = 2.5 # smoothing the probabilities
        with torch.inference_mode():
            for model in classification_models:
                out = model(**inputs)
                logits = out.logits
                probs = F.softmax(logits / t, dim=-1)
                per_model_probs.append(probs)

        # ---- PRINT FULL 8-CLASS DISTRIBUTIONS FOR EACH MODEL ----
        num_classes = per_model_probs[0].shape[1]  # should be 8

        print("\n================== MODEL PROBABILITY TABLES ==================\n")

        for m_idx, probs in enumerate(per_model_probs, start=1):
            print(f"\n---------------------- MODEL {m_idx} ----------------------")
            print("Candidate Row | " + "  ".join([f"C{c}" for c in range(num_classes)]))
            print("-" * (16 + 6 * num_classes))

            # probs: shape [N_candidates, num_classes]
            for row_idx, p in enumerate(probs):
                row_values = "  ".join([f"{p[c].item():.3f}" for c in range(num_classes)])
                print(f"{row_idx:^14} | {row_values}")

        print("\n============================================================\n")




        # Computing ensemble average
        ensemble_probs = torch.stack(per_model_probs).mean(dim=0)


        #Extracting class columns
        p0 = ensemble_probs[:, 0] # agree
        p1 = ensemble_probs[:, 1] # disagree
        p2 = ensemble_probs[:, 2] # discuss


        # ----- RULE 1: DISAGREE -------
        best_row = torch.argmax(p1).item()
        best_p1 = p1[best_row].item()

        if best_p1 > disagree_threshold:
            print("\n[RULE 1] Condition met → DISAGREE INTERRUPTION TRIGGERED.")
            faiss_row = candidate_rows[best_row]
            headline_id = headline_id_list[faiss_row]
            chosen_text = headlines[headline_id]

            stop_transcription.set()
            with transcription_condition:
                transcription_condition.notify_all()


            say = "Sorry to interrupt you, but " + chosen_text
            audio_file = tts_callback(say)
            if audio_file:
                play_callback(audio_file)
            stop_classification.set()
            break



        #------- RULE 2: AGREE (Backchannel) --------
        best_row = torch.argmax(p0).item()
        best_p0 = p0[best_row].item()

        if best_p0 > agree_threshold:
            print("\n[RULE 2] Condition met → BACKCHANNEL response will be played (continue listening).")
            try:
                play_callback(backchannel_wav_path)
            except:
                pass


            discuss_streak = 0
            continue





        #--------- RULE 3: DISCUSS (Tangentialization) ---------
        best_row = torch.argmax(p2).item()
        best_p2_val = p2[best_row].item()

        if best_p2_val >= discuss_threshold:
            discuss_streak += 1
        else:
            discuss_streak = 0


        if discuss_streak > discuss_needed_streak:
            print("\n[RULE 3] Condition met → TANGENTIALIZATION INTERRUPTION TRIGGERED.")
            faiss_row = candidate_rows[best_row]
            headline_id = headline_id_list[faiss_row]
            chosen_text = headlines[headline_id]

            stop_transcription.set()
            with transcription_condition:
                transcription_condition.notify_all()


            say = ("Let me briefly reflect. It seems you are exploring ideas related to " + chosen_text + ". Do you want a quick summary or connection to related facts?")

            audio_file = tts_callback(say)
            if audio_file:
                play_callback(audio_file)
            stop_classification.set()
            break

        print("[CLASSIFY] No interruption triggered this cycle. Waiting for next transcription...\n")








