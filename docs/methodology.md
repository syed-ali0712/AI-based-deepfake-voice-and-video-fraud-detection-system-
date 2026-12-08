# Detection Methodology — TRUTHGUARD AI

## 1. Audio Deepfake Detection Methodology

### 1.1 Preprocessing
- Validated audio (or audio extracted from video containers via PyAV) is decoded to 32-bit float mono at `16,000 Hz`.
- Clips shorter than `0.5s` are rejected; clips shorter than `1.5s` receive a reliability penalty in the fusion engine.

### 1.2 Acoustic Feature Analysis
Measurable signal descriptors computed via `librosa`:
- **MFCCs (13 coefficients):** Captures vocal tract spectral envelope statistics.
- **Log-Mel Spectrogram (64 bands):** Visualizes harmonic structure, high-frequency roll-off, or vocoder banding.
- **Spectral Centroid & Zero-Crossing Rate (ZCR):** Tracks brightness and noisiness across time.
- **Spectral Flatness:** Distinguishes tonal speech from noise-like or vocoder-synthesized bands.
- **RMS Energy & Voice Activity Intervals:** Identifies active speech regions vs. silence.
- **Fundamental Frequency ($F_0$ via YIN):** Measures pitch mean, standard deviation, and voiced frame ratio.
- **Temporal Flux Spikes:** Flags abrupt energy discontinuities suggestive of splicing.

*Policy:* Acoustic descriptors are presented as supporting indicators and **never** treated individually as proof of deepfake generation.

### 1.3 AI Speech Classification
- Uses verified Apache-2.0 `Wav2Vec2ForSequenceClassification` checkpoints (default: `MelodyMachine/Deepfake-audio-detection-V2`).
- Audio is segmented into overlapping `5.0s` windows (`2.5s` hop, capped at 24 windows) so longer recordings are not silently truncated at 5 seconds.
- `id2label` is resolved dynamically from `config.json`. Mean score, max score, inter-window standard deviation, and normalized binary Shannon entropy are recorded.

---

## 2. Video Deepfake Detection Methodology

### 2.1 Frame Sampling & Face Localization
- Frames are sampled uniformly at a configurable interval (default `0.5s`, bounded up to 60 frames in UI / 90 hard cap).
- Face detection runs via **MediaPipe Face Landmarker** (Apache-2.0) with automatic **OpenCV Haar Cascade** fallback when offline.
- Detected bounding boxes are expanded by a `25%` square margin and resized to `224x224` RGB face crops.
- Frames with zero detected faces are explicitly counted and excluded from facial scoring (background textures are never scored as "authentic faces").

### 2.2 Facial Deepfake Classification & Visual Indicators
- Each face crop is evaluated by a `ViTForImageClassification` model (default: `prithivMLmods/Deep-Fake-Detector-v2-Model`, Apache-2.0).
- Multi-face scenes evaluate all detected faces per frame and track the highest-risk score plus face count.
- Auxiliary non-classifier visual checks measure inter-frame pixel difference, Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), inner-vs-full Laplacian sharpness ratio, and face-to-background luminance difference.

---

## 3. Experimental Audio-Video Lip-Sync Methodology
- **Explicitly labelled Experimental:** Combines MediaPipe mouth-opening dynamics (MAR baseline offset + temporal derivative) with the interpolated audio RMS speech envelope at matching timestamps.
- Computes zero-lag Pearson correlation ($r$), lagged cross-correlation across $\pm 4$ frames, speech-without-mouth ratio, and mouth-without-speech ratio.
- Used strictly as a low-weight advisory signal in fusion; never treated as a standalone deepfake verdict.

---

## 4. Uncertainty- & Conflict-Aware Multimodal Fusion
1. **Quality Weighting:** Modality base weights are scaled by clip duration, speech activity presence, and face coverage ratio.
2. **Uncertainty Attenuation:** Effective weight decreases as Shannon entropy and temporal score variance rise: $w_{\text{eff}} = w_{\text{rel}} \cdot \max(0.15, 1 - 0.6 \cdot u)$.
3. **Conflict Handling:** If primary AI modalities point in opposite directions (e.g., audio `manipulated` while video `authentic_consistent`), the engine flags a cross-modal conflict (explaining single-modality forgery such as voice cloning over real video vs. domain mismatch) and defaults to `Inconclusive` unless one primary modality shows overwhelming low-uncertainty evidence ($\ge 0.80$, $u < 0.45$).
4. **Three Permitted Outputs:** `Potentially manipulated`, `No strong manipulation indicators detected`, or `Inconclusive`.
