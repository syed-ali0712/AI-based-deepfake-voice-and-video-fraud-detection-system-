# System Architecture & Data Flow — TRUTHGUARD AI

## 1. Architectural Principles
1. **Modular Separation:** UI (`ui/`), orchestration (`modules/`), model wrappers (`models/`), persistence (`database/`), and stateless helpers (`utils/`) are strictly decoupled so each detector can be unit-tested without Streamlit.
2. **Security by Design:** Uploads undergo extension allowlist checks, magic-byte verification, size bounds, filename sanitization, and isolated temporary file shredding (`secure_temp_media_file`).
3. **Fail-Safe Honesty:** Missing faces, absent audio tracks, offline models, or conflicting predictions never crash the pipeline or fabricate "Real/Fake" labels—they degrade gracefully to `Inconclusive` with explicit explanations.

---

## 2. End-to-End Data Flow

```text
[User Upload (Bytes)]
        │
        ▼
[1. file_validator.py] ──(fail)──► [Structured Error; No Temp File Written]
        │ (pass + SHA-256)
        ▼
[2. preprocessing.py]  ──► Isolated temp file (deleted automatically on exit)
        │
        ├──► Audio Stream (16 kHz mono float32 via SoundFile / PyAV)
        │       ├──► feature_extractor.py (MFCC, Mel, F0, ZCR, RMS, VAD)
        │       └──► audio_model.py (Sliding-window Wav2Vec2 inference)
        │
        ├──► Video Stream (OpenCV metadata + uniform frame sampling)
        │       ├──► video_model.py (MediaPipe / Haar face crop 224x224 + ViT)
        │       └──► feature_extractor.py (EAR, MAR, boundary sharpness, luma delta)
        │
        └──► Audio-Video Sync (lipsync_detector.py — EXPERIMENTAL)
                └──► Mouth Aspect Ratio velocity/opening vs. Audio RMS envelope
        │
        ▼
[3. fusion_engine.py]
    • Evaluates modality availability & data quality (duration, face coverage, VAD)
    • Attenuates weights using Shannon entropy & temporal variance
    • Detects cross-modal conflicts
    • Emits: "Potentially manipulated" | "No strong manipulation indicators detected" | "Inconclusive"
        │
        ├──► [4. plotting.py] ──► Interactive Plotly charts + PNG report snapshots
        ├──► [5. history_manager.py] ──► SQLite metadata log (media NOT stored unless opted in)
        └──► [6. report_generator.py] ──► Downloadable ReportLab PDF forensic report
```

---

## 3. Hardware Execution Model
- `ModelManager.get_hardware_profile()` inspects `torch.cuda.is_available()`.
- When CUDA is detected, it executes a tiny probe tensor (`torch.ones((2, 2), device="cuda")`) before committing to GPU inference. This catches architecture mismatches (such as NVIDIA RTX 5050 Blackwell `sm_120` running on non-`cu128` PyTorch wheels) and automatically falls back to CPU with a clear UI status note.
- Loaded Hugging Face models are cached in memory per `(modality, model_id, device)` tuple so Streamlit UI interactions do not reload hundreds of megabytes per click.
