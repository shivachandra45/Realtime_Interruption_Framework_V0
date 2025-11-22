# Real-Time Interruption framework for Semantic Disagreement
This project implements a real-time speech interruption framework that detects semantic disagreement between a user’s spoken utterance and a given reference text.
The system uses a transformer encoder stance classifier to determine whether the model should deliver an interruptive response.
The audio is processed in real-time, transcribed using Whisper ASR, encoded using sentence-transformer models, and evaluated against interruption rules optimized during training.

-----------------------------------------------------------------------------------------------

## Installation
This project supports GPU-only execution. Two setups are provided: ROCm (AMD GPUs) and CUDA (NVIDIA GPUs).

### 1. AMD GPU Setup (ROCm)
Use the provided ROCm environment file:
```bash
conda env create -f environment_rocm.yml
conda activate thesis_env_rocm
```

Or install via pip:
```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/rocm6.1
pip install -r requirements.txt
```

### 2. NVIDIA GPU Setup (CUDA)
Install the CUDA build of PyTorch, then the remaining dependencies:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

----------------------------------------------------------------------------------------------

## To run the Framework
To start the real-time interruption pipeline:
```bash
python real_time_interruption.py
```
Make sure your microphone is enabled.

----------------------------------------------------------------------------------------------

## Dataset
The dataset used for classification is adopted from stance-related text datasets.
Article bodies were rewritten into natural conversational-style speech to match real-time
ASR output.
Each segment is labelled with one of the stance classes used by the interruption model.

[Dataset Link](https://github.com/shivachandra45/interruption-dataset-and-models)

----------------------------------------------------------------------------------------------

## Model Checkpoints
Some of the fine-tuned models used for real-time interruption are available here:
[Models](models)
or can also be downloaded from here:
[Models Link](https://github.com/shivachandra45/interruption-dataset-and-models)

-----------------------------------------------------------------------------------------------

## Demo Videos
Demonstration videos showing the system behaviour in disagreement scenarios are recorded
and uploaded to YouTube and the links to those videos are available here:
[YouTube Links](results/demo_videos.md)

----------------------------------------------------------------------------------------------

## Citation
If you use this framework in academic work, or inspired from this and extended further research
on the topic, cite as:
```bibtex
﻿@mastersthesis{Kandula2009090,
   author = {Kandula, Shiva Chandra},
   institution = {Blekinge Institute of Technology, Department of Computer Science},
   pages = {71},
   school = {, Department of Computer Science},
   title = {Developing a Framework for Semantic Disagreement Interruption Turn-taking Model},
   keywords = {Semantic Disagreement Interruption, Turn-taking, Verbal Conversations, Human-Computer Interaction, Spoken Dialogue Systems, Conversational Agents, Interruption behaviour},
   abstract = {Background: Spoken Dialogue Systems increasingly strive to exhibit natural and context-aware conversational behaviour. While existing turn-taking models have achieved progress in predicting turn-shifts and backchannels using prosodic or lexical cues, the ability to strategically interrupt based on semantic understanding, such as when a user expresses disagreement or factual inconsistency, remains largely unexplored. Objectives: This thesis investigates the development of a real-time interruption framework capable of detecting semantic disagreement between a user’s spoken input and a trusted reference statement. The objective is to enable a conversational agent to make contextually appropriate interruption turn-taking decisions by modelling both the stance relationship and the pragmatic conditions under which interruptions are justified. Methods: A custom dataset was constructed by adapting the Fake News Challenge (FNC-1) corpus into a conversational, speech-like format encompassing eight semantically nuanced classes. The framework recommends suitable components for real-time operation, including an automatic speech recognition (ASR) architecture for transcription, scalable reference retrieval through similarity search, and a pre-trained encoder-only transformer for stance classification. Model performance was evaluated using accuracy, macro F1, and an F1-score on the class of interest. Results: The proposed dataset comprises approximately 1,400 labelled text pairs across eight semantically nuanced classes. The Transformer Transducer architecture was identified as an appropriate ASR model for real-time transcription. The DistilBERT encoder-only transformer was fine-tuned and evaluated under varying training configurations, achieving a best accuracy of 0.66, macro F1 of 0.51, and 0.48 F1 score on the class of interest. Precision–recall analysis further revealed that model responsiveness could be fine-tuned via threshold selection to balance conservative and assertive interruption strategies. The framework also demonstrated scalability through similarity search and responsiveness through parallel ASR-classification processing. Conclusions: The study highlights both the feasibility and challenges of modelling interruption behaviour driven by semantic disagreement. Although current performance remains moderate due to dataset size and class imbalance, the proposed framework establishes a foundation for real-time, semantically grounded interruption modelling. Future directions include integrating spoken language models, reasoning-based decision mechanisms, and empirical identification of temporal cues for interruption timing to develop more socially aware and human-like conversational agents. },
   year = {2025}
}
```

-----------------------------------------------------------------------------------------------

## Contact
For questions or collaborations:
Shiva Chandra Kandula
Email: shivachandra150@gmail.com


