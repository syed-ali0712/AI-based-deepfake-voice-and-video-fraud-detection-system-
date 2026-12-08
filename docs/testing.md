# Testing & Validation Strategy — TRUTHGUARD AI

TRUTHGUARD AI strictly separates four levels of verification so software correctness is never confused with empirical benchmark performance:

## 1. Unit Testing (`pytest`)
Tests isolated functions and edge cases using deterministic synthetic waveforms, generated MP4 containers, and explicit mocks:
- **`tests/test_validation.py`:** Empty uploads, unsupported extensions, spoofed magic bytes (fake WAV/MP4 headers), kind mismatches, oversized buffers, path traversal filename sanitization, SHA-256 verification.
- **`tests/test_audio.py`:** Audio feature extraction (13 MFCCs, speech intervals, 16 kHz resampling), offline model load failure fallback, corrupted WAV rejection, and very short clip rejection (< 0.5s).
- **`tests/test_video.py`:** Missing faces (`no_faces` state), corrupted MP4 failure, multi-face tracking counts, missing audio stream (`no_audio`), and muxed audio-video container handling.
- **`tests/test_fusion.py`:** All three permitted fusion outcomes, unavailable modality fallback to `Inconclusive`, moderate cross-modal conflict resolution, and verification that experimental lip-sync never declares a deepfake on its own.
- **`tests/test_database.py`:** SQLite schema creation, zero-state dashboard stats, CRUD operations, type/result filtering, and entry deletion.
- **`tests/test_reports.py`:** ReportLab PDF generation (`%PDF-` header), embedded Matplotlib PNG chart rendering, and suspicious snapshot embedding.

## 2. Integration Testing
End-to-end execution of the Streamlit pipeline and Hugging Face model loading:
- Verifies real Hugging Face checkpoint download, `AutoModelForAudioClassification` + `AutoModelForImageClassification` forward passes, MediaPipe Face Landmarker inference, SQLite persistence, and ReportLab PDF generation on local Windows hardware.

## 3. Model Evaluation (Methodology Only — No Fabricated Metrics)
Pretrained third-party checkpoints (`MelodyMachine/Deepfake-audio-detection-V2`, `prithivMLmods/Deep-Fake-Detector-v2-Model`) report high validation scores on their authors' training splits, **which must not be assumed to hold on unseen real-world data**. To report accuracy, precision, recall, F1, or Equal Error Rate (EER) academically:
1. Select an openly licensed, documented benchmark dataset (e.g., ASVspoof evaluation partition for audio; FaceForensics++ / DFDC / Celeb-DF for video) with strict speaker/subject disjointness.
2. Run batch inference across all labeled samples using identical preprocessing (`16 kHz` mono, `224x224` face crops) and record raw scores + `Inconclusive` abstention rate.
3. Compute confusion matrix, ROC-AUC, EER, Precision, Recall, and F1 per generator family and compression level.

## 4. Real-World Performance Validation
Evaluate robustness under realistic degradations (WhatsApp/YouTube re-encoding, background street noise, variable frame rates, off-angle faces, and modern commercial voice-cloning APIs) before any operational deployment.
