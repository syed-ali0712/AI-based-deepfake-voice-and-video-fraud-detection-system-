# Known Limitations & Responsible Use — TRUTHGUARD AI

1. **Domain Shift & Concept Drift:** Pretrained Hugging Face audio (`Wav2Vec2`) and image (`ViT`) classifiers are trained on specific historical deepfake generators. Newer diffusion-based face synthesis, neural audio codecs, or zero-shot voice-cloning engines can evade detection (false negatives).
2. **Compression & Environmental Artifacts:** Heavy social-media transcoding (low-bitrate AAC/MP3, H.264 macroblocking), background noise, or harsh lighting can trigger false positives or elevated uncertainty.
3. **Uncalibrated Probabilities:** Raw softmax outputs from `AutoModelForAudioClassification` and `AutoModelForImageClassification` are not calibrated real-world posterior probabilities.
4. **Frame-Level Visual Scope:** The integrated ViT classifiers evaluate individual 224×224 face crops independently and do not natively model long-range 3D temporal identity consistency.
5. **Experimental Lip-Sync Module:** The Audio-Video synchronization module measures correlation between MediaPipe Mouth Aspect Ratio (MAR) dynamics and audio RMS energy. It is **experimental** and cannot replace a dedicated neural SyncNet/AV-HuBERT detector; off-screen narration, background music, or side-profile poses degrade correlation.
6. **Non-Face / Non-Speech Clips:** Videos without detectable faces (`no_faces`) or silent/non-speech audio clips yield `Inconclusive` rather than guessing.
7. **SHA-256 Traceability Scope:** A SHA-256 hash proves byte-level integrity of the uploaded file from the moment of analysis onward—it does **not** prove whether the media was authentic before upload.
8. **Not Legal Proof:** Outputs are an investigative triage aid and must be corroborated by human forensic review and chain-of-custody records.
