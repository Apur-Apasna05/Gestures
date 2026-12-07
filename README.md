# Samvaad (SignBridge)

**Real-Time Multimodal Sign Language Communication & Accessibility Platform**

**Samvaad** (संवाद / *Dialogue*) is an AI-powered multimodal sign language recognition and translation system. It bridges communication between Deaf/Hard-of-Hearing individuals and hearing partners in real time through dual-hand tracking, 478-point 3D facial expression analysis, non-manual linguistic marker fusion, English/Hindi translation, asynchronous text-to-speech (TTS), speech-to-text (STT) for hearing partners, and a FastAPI web dashboard.

---

## Architecture

```mermaid
flowchart TD
    Cam["Webcam Video Stream (30 FPS)"] --> MP_Hands["MediaPipe Hand Tracker (21 Landmarks x 2)"]
    Cam --> MP_Face["MediaPipe FaceMesh (478 Landmarks)"]

    MP_Hands --> Norm["Translation & Scale Normalizer"]
    Norm --> StaticClf["Static Gesture Classifier (RF / SVM / MLP / MNIST CNN)"]
    Norm --> SeqBuf["Dynamic Sequence Buffer"] --> DynGRU["PyTorch Bi-Directional GRU / LSTM"]
    MP_Hands --> BiMan["Bimanual Geometry & Two-Handed Classifier"]

    MP_Face --> NonManual["Non-Manual Feature Extractor (Brows / Mouth / Head Pose)"]
    NonManual --> ExprClf["Facial Expression Classifier"]
    NonManual --> Emo["Multimodal Emotion Analyzer (Valence / Arousal)"]

    StaticClf & DynGRU & BiMan --> TempSmooth["Temporal Hand Smoother"]
    ExprClf --> ExprSmooth["Temporal Expression Smoother"]

    TempSmooth & ExprSmooth --> Fusion["Multimodal Sign + Expression Fusion Engine"]
    Fusion --> Boundary["Continuous Sign Segmentation & Boundary Detector"]
    Boundary --> SentEngine["Word Buffer & Sentence Formation Engine"]

    SentEngine --> ContextMgr["Conversation Memory & Topic Disambiguator"]
    ContextMgr --> Trans["Natural Language Translation (English / Hindi)"]

    Trans --> TTS["Async pyttsx3 Speech Synthesizer"]
    TTS --> Voice["Speaker Audio Output"]

    Mic["Hearing Partner Voice"] --> STT["Speech-to-Text Listener"] --> ContextMgr

    ContextMgr & Fusion & Trans --> WebHub["FastAPI WebSocket Hub & Web Dashboard"]
```

---

## Key Capabilities

| Module | Purpose |
| :--- | :--- |
| **Hand & Face Tracking** | MediaPipe 21-point dual-hand tracking and 478-point 3D facial mesh extraction |
| **Static & Alphabet Recognition** | Random Forest, SVM, MLP, finger-state rules, and Sign Language MNIST CNN/RF models |
| **Dynamic & Bimanual Signs** | PyTorch GRU/LSTM temporal sequence modeling and two-handed bimanual geometry |
| **Non-Manual Markers & Emotion** | Facial expression classification, valence/arousal analysis, and sign-expression fusion |
| **Continuous Sentence Pipeline** | Coarticulation boundary detection, word buffering, and sentence formation rules |
| **Dialogue & Translation** | Conversation memory, topic disambiguation, and bi-directional English / Hindi translation |
| **Voice & Web Accessibility** | Async `pyttsx3` TTS, hearing-partner STT, OpenCV desktop HUD, and FastAPI WebSocket UI |

---

## Repository Structure

```text
gestures/
├── app/
│   └── main.py                     # ASGI app re-export
├── backend/
│   ├── app/                        # Application entrypoint wrapper
│   ├── benchmarking/               # Latency & pipeline profiler
│   ├── camera/                     # Camera capture, exceptions & diagnostics
│   ├── config/                     # Settings, logging & vocabulary config
│   ├── conversation/               # Dialogue memory, context & disambiguation
│   ├── data_collection/            # Recording studio & Sign Language MNIST loader
│   ├── dynamic_gesture/            # PyTorch GRU/LSTM sequence models & trainer
│   ├── emotion/                    # Multimodal emotion & sentiment analyzer
│   ├── expression_recognition/     # Facial expression classifier & smoother
│   ├── face_detection/             # 478-point FaceMesh & non-manual markers
│   ├── gesture_recognition/        # Static, finger-state & MNIST classifiers
│   ├── hand_detection/             # Dual-hand landmark detector & visualizer
│   ├── multimodal_fusion/          # Sign + facial expression semantic fusion
│   ├── personalization/            # User calibration profiles
│   ├── preprocessing/              # Landmark normalization & feature extraction
│   ├── segmentation/               # Continuous sign boundary detection
│   ├── sentence_formation/         # Word buffer & sentence construction rules
│   ├── server/                     # FastAPI server, WebSockets & static web UI
│   ├── stt/                        # Speech-to-text listener
│   ├── tests/                      # Unit and integration test suite
│   ├── translation/                # English / Hindi grammar & translation
│   ├── tts/                        # Asynchronous speech synthesizer & audio player
│   ├── two_handed/                 # Bimanual geometry & compound sign classifier
│   ├── vocabulary/                 # ISL dictionary loader & registry
│   ├── collect_data.py             # CLI: interactive dataset collector
│   ├── main.py                     # Live multimodal runtime & OpenCV HUD
│   ├── train_dynamic_model.py      # CLI: train GRU/LSTM dynamic gesture model
│   └── train_static_model.py       # CLI: train RF/MLP/SVM static gesture model
├── config/
│   └── vocabularies/isl_core.json  # Core ISL vocabulary profile
├── data/
│   └── vocabulary/                 # Sign Language MNIST label mapping
├── models/
│   ├── face_landmarker.task        # MediaPipe face landmarker bundle
│   └── hand_landmarker.task        # MediaPipe hand landmarker bundle
├── diagnose_camera.py              # Camera & hand tracking diagnostic runner
├── requirements.txt                # Python dependencies
├── run_app.py                      # Launch desktop OpenCV HUD pipeline
├── run_server.py                   # Launch FastAPI web dashboard
└── train_mnist.py                  # Train Sign Language MNIST CNN & Random Forest
```

---

## Quickstart

### 1. Setup Environment (PowerShell)

```powershell
cd c:\gestures
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch the Web Dashboard

```powershell
python run_server.py
```

Open **`http://127.0.0.1:8000`** in your browser.

### 3. Launch the Desktop OpenCV HUD

```powershell
python run_app.py
```

| Key | Action |
| :--- | :--- |
| `Q` | Quit application |
| `C` | Clear current sentence buffer |
| `Enter` | Commit current sentence to dialogue history and vocalize |
| `V` | Toggle Voice Synthesis (TTS on/off) |
| `H` | Switch Target Language (English ↔ Hindi) |
| `P` | Simulate hearing partner reply in conversation context |

### 4. Dataset Verification, Training & Diagnostics

```powershell
# Verify Sign Language MNIST dataset loader (downloads via kagglehub if not present locally)
python backend/data_collection/mnist_dataset.py

# Train Sign Language MNIST CNN and Random Forest models
python train_mnist.py

# Run camera and hand detection diagnostic
python diagnose_camera.py
```

### 5. Run the Test Suite

```powershell
pytest backend/tests/ -v
```

---

## Deploying Online (GitHub Pages + FastAPI Backend)

GitHub Pages serves static HTML/CSS/JS only (it cannot execute Python/FastAPI directly):

1. **Frontend (GitHub Pages)**:
   - In your GitHub repo **Settings → Pages**, set **Source** to `Deploy from a branch`, branch `main`, folder `/ (root)`.
   - GitHub Pages will serve `index.html` at `https://<username>.github.io/Gestures/` (instead of showing `README.md`).
2. **Backend (Render / Railway / Cloud Host)**:
   - Deploy this repo as a Python web service using the included `Procfile` / start command:
     ```bash
     uvicorn backend.server.app:app --host 0.0.0.0 --port $PORT
     ```
   - Paste your hosted backend URL (e.g. `https://your-app.onrender.com`) into the **FastAPI Backend Connection** bar at the top of the GitHub Pages site and click **Connect** (or append `?backend=https://your-app.onrender.com` to the URL).
