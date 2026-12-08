# Patent-Oriented Research & Innovation Notes (Academic Reference)

> **Scope & Honesty Notice:** Using AI models alone does **not** make a software system patentable. This document separates **currently implemented baseline engineering** inside TRUTHGUARD AI from **potential future research directions** that would require formal prior-art searches (USPTO/WIPO/Google Patents) and empirical benchmark validation before any patent filing. No novelty or prior-art clearance is claimed without formal search evidence.

---

## Candidate Technical Contribution Area 1: Uncertainty- & Conflict-Aware Multimodal Evidence Fusion

1. **Technical Problem:** Many multimodal deepfake detectors average audio and video probabilities (`0.5 * P_audio + 0.5 * P_video`). Naive averaging fails in two real-world fraud scenarios:
   - *Partial manipulation:* Only one modality is forged (e.g., cloned voiceover dubbed onto an authentic video clip), causing the averaged score to sit near `0.5` and miss the fraud.
   - *Degraded/missing modality:* Missing faces, short speech segments, or high model entropy corrupt the average and produce false certainty.
2. **Proposed Technical Solution (Implemented Baseline vs. Research Extension):**
   - *Implemented in `modules/fusion_engine.py`:* Entropy- and temporal-variance-attenuated weighting combined with data-quality penalties (duration, speech activity, face coverage) and explicit cross-modal conflict detection that triggers `Inconclusive` under moderate conflict or single-modality escalation under high-certainty asymmetry.
   - *Future Research Extension:* Learned Dirichlet/evidential deep learning or conformal prediction intervals over heterogeneous forensic detectors to provide mathematically guaranteed coverage bounds rather than heuristic thresholds.
3. **What May Be Novel:** Jointly modeling cross-modal asymmetry (expected in single-modality voice-clone attacks) alongside abstention-first uncertainty gating in forensic triage pipelines.
4. **Overlapping Existing Approaches:** Dempster-Shafer evidence theory, Bayesian sensor fusion, Multimodal Emotion/Deepfake late-fusion networks, and selective classification with abstention ("reject option").
5. **How Novelty Could Be Evaluated:** Compare fixed-weight averaging vs. conflict-aware abstention on a mixed dataset containing (a) audio-only fakes, (b) video-only fakes, (c) both-fake, and (d) compressed real clips, measuring Risk-Coverage (AURC) and false-accusation rate.

---

## Candidate Technical Contribution Area 2: Temporal Discrepancy & Frame-Window Variance Profiling

1. **Technical Problem:** Attackers frequently inject brief manipulated segments (e.g., altering two words in a 20-second recording or swapping faces in key frames), which get diluted by whole-clip mean pooling.
2. **Proposed Technical Solution (Implemented Baseline vs. Research Extension):**
   - *Implemented:* Overlapping sliding-window audio inference (`5.0s` windows / `2.5s` hop) + frame-level temporal difference and variance tracking (`std_fake_prob`, suspicious timestamp localization).
   - *Future Research Extension:* Adaptive change-point detection coupling acoustic spectral-flux spikes directly with facial landmark velocity discontinuities to localize splice boundaries at sub-second resolution.
3. **What May Be Novel:** Cross-domain splice-boundary alignment linking acoustic flux anomalies with visual landmark/exposure jumps for explainable localization.
4. **Overlapping Existing Approaches:** Audio splicing forensics (ENF/spectral flux) and temporal forgery localization networks (e.g., ActionFormer/UMT-style boundary detectors on FakeAVCeleb / LAV-DF).
5. **How Novelty Could Be Evaluated:** Evaluate temporal IoU (Intersection over Union) and AP@tIoU on partially manipulated datasets such as LAV-DF or PartialSpoof.

---

## Candidate Technical Contribution Area 3: Traceable, Privacy-Preserving Forensic Evidence Packaging

1. **Technical Problem:** Standard AI web demos return an ephemeral label without cryptographic binding to the exact input byte stream, model versions, or uncertainty caveats, creating chain-of-custody gaps while also risking privacy leaks by retaining uploaded sensitive recordings.
2. **Proposed Technical Solution:**
   - *Implemented:* Ephemeral temp-file processing (zero default media retention) paired with streaming SHA-256 byte-stream hashing, model ID/license logging, fusion audit tables, and embedded visual evidence inside deterministic ReportLab PDF reports.
   - *Future Research Extension:* Cryptographically signed (Ed25519/C2PA-compatible) forensic attestation bundles binding input hashes, deterministic preprocessing configs, and model weight digests without retaining raw PII media.
3. **What May Be Novel / Overlapping:** Overlaps significantly with C2PA (Coalition for Content Provenance and Authenticity) and standard digital forensics chain-of-custody hashing; patentability would likely be low unless tied to a specific privacy-preserving zero-knowledge or hardware-attested verification protocol.

---

## Summary Distinction: Implemented vs. Future Research

| Capability | Status in TRUTHGUARD AI |
| :--- | :--- |
| Security validation, SHA-256 traceability, ephemeral cleanup | **Implemented** |
| Sliding-window Wav2Vec2 + ViT face-crop inference | **Implemented** |
| Experimental MAR-vs-RMS lip-sync temporal correlation | **Implemented (Experimental)** |
| Entropy/variance-attenuated conflict-aware 3-outcome fusion | **Implemented (Heuristic Baseline)** |
| ReportLab forensic PDF + SQLite audit log | **Implemented** |
| Conformal uncertainty calibration / Evidential fusion | **Future Research Idea** |
| Trained SyncNet/AV-HuBERT cross-modal splice localization | **Future Research Idea** |
| Cryptographically signed C2PA attestation manifests | **Future Research Idea** |
