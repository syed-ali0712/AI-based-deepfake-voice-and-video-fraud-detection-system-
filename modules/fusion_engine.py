"""Uncertainty- and conflict-aware multimodal evidence fusion engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from config import (
    OUTCOME_AUTHENTIC_INDICATORS,
    OUTCOME_INCONCLUSIVE,
    OUTCOME_MANIPULATED,
)
from modules.audio_detector import AudioAnalysisResult
from modules.lipsync_detector import LipSyncAnalysisResult
from modules.video_detector import VideoAnalysisResult


@dataclass
class ModalityContribution:
    """Audit record of how one modality influenced the fusion verdict."""

    modality: str
    available: bool
    raw_manipulation_score: float | None
    reliability_weight: float
    effective_weight: float
    uncertainty: float | None
    signal_direction: str  # "manipulated", "authentic_consistent", "uncertain", "unavailable"
    notes: str


@dataclass
class FusionDecision:
    """Final multimodal evidence fusion decision with full auditability."""

    outcome: str  # One of OUTCOME_MANIPULATED, OUTCOME_AUTHENTIC_INDICATORS, OUTCOME_INCONCLUSIVE
    evidence_index: float | None  # Internal weighted signal in [0, 1], NOT a calibrated probability
    uncertainty_level: str  # "Low", "Moderate", "High"
    conflict_detected: bool
    conflict_summary: str | None
    modalities_evaluated: list[str]
    contributions: list[ModalityContribution]
    explanation: str
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "evidence_index": self.evidence_index,
            "uncertainty_level": self.uncertainty_level,
            "conflict_detected": self.conflict_detected,
            "conflict_summary": self.conflict_summary,
            "modalities_evaluated": self.modalities_evaluated,
            "contributions": [
                {
                    "modality": c.modality,
                    "available": c.available,
                    "raw_manipulation_score": c.raw_manipulation_score,
                    "reliability_weight": c.reliability_weight,
                    "effective_weight": c.effective_weight,
                    "uncertainty": c.uncertainty,
                    "signal_direction": c.signal_direction,
                    "notes": c.notes,
                }
                for c in self.contributions
            ],
            "explanation": self.explanation,
            "limitations": self.limitations,
        }


def _direction_from_score(score: float | None, uncertainty: float) -> str:
    if score is None:
        return "unavailable"
    if uncertainty >= 0.78:
        return "uncertain"
    if score >= 0.62:
        return "manipulated"
    if score <= 0.35:
        return "authentic_consistent"
    return "uncertain"


def fuse_multimodal_evidence(
    *,
    audio_result: AudioAnalysisResult | None = None,
    video_result: VideoAnalysisResult | None = None,
    lipsync_result: LipSyncAnalysisResult | None = None,
) -> FusionDecision:
    """Combine available audio, video, and experimental lip-sync evidence without naive averaging."""
    contributions: list[ModalityContribution] = []
    evaluated: list[str] = []
    limitations: list[str] = []

    # 1. Audio modality evaluation
    if audio_result is not None:
        evaluated.append("Audio")
        inf = audio_result.model_inference
        if inf is not None and inf.available and inf.mean_fake_prob is not None:
            raw_score = float(inf.mean_fake_prob)
            ent = float(inf.mean_entropy if inf.mean_entropy is not None else 0.5)
            std = float(inf.std_fake_prob if inf.std_fake_prob is not None else 0.0)
            uncertainty = float(np.clip(0.65 * ent + 0.35 * min(1.0, std * 2.5), 0.0, 1.0))

            # Quality penalties
            quality_factor = 1.0
            notes_parts: list[str] = [f"Mean AI score={raw_score:.2f}, entropy={ent:.2f}."]
            if audio_result.duration_sec < 1.5:
                quality_factor *= 0.6
                notes_parts.append("Short clip (<1.5s) attenuates reliability.")
            if audio_result.features and not audio_result.features.speech_intervals:
                quality_factor *= 0.45
                notes_parts.append("Minimal active speech detected; score reliability reduced.")

            base_rel = 0.48 * quality_factor
            eff_w = base_rel * max(0.15, 1.0 - 0.6 * uncertainty)
            contributions.append(
                ModalityContribution(
                    modality="Audio Deepfake Detector",
                    available=True,
                    raw_manipulation_score=round(raw_score, 4),
                    reliability_weight=round(base_rel, 4),
                    effective_weight=round(eff_w, 4),
                    uncertainty=round(uncertainty, 4),
                    signal_direction=_direction_from_score(raw_score, uncertainty),
                    notes=" ".join(notes_parts),
                )
            )
        else:
            contributions.append(
                ModalityContribution(
                    modality="Audio Deepfake Detector",
                    available=False,
                    raw_manipulation_score=None,
                    reliability_weight=0.0,
                    effective_weight=0.0,
                    uncertainty=1.0,
                    signal_direction="unavailable",
                    notes="Audio AI model unavailable or failed; acoustic descriptors alone cannot classify deepfakes.",
                )
            )
        limitations.extend(audio_result.limitations[:2])

    # 2. Video modality evaluation
    if video_result is not None:
        evaluated.append("Video")
        if (
            video_result.status == "completed"
            and video_result.mean_fake_prob is not None
            and video_result.frames_with_faces > 0
        ):
            # Combine mean and upper-percentile presence (catches brief manipulated segments)
            mean_p = float(video_result.mean_fake_prob)
            max_p = float(video_result.max_fake_prob or mean_p)
            raw_score = 0.75 * mean_p + 0.25 * max_p
            ent = float(video_result.mean_entropy if video_result.mean_entropy is not None else 0.5)
            std = float(video_result.std_fake_prob if video_result.std_fake_prob is not None else 0.0)
            uncertainty = float(np.clip(0.60 * ent + 0.40 * min(1.0, std * 2.2), 0.0, 1.0))

            face_cov = video_result.frames_with_faces / max(1, video_result.frames_analysed)
            quality_factor = 1.0
            notes_parts = [
                f"Mean face score={mean_p:.2f}, max={max_p:.2f}, face coverage={face_cov:.0%}."
            ]
            if video_result.frames_with_faces < 3 or face_cov < 0.25:
                quality_factor *= 0.55
                notes_parts.append("Sparse face detections reduce reliability.")
            if video_result.max_faces_in_frame > 1:
                notes_parts.append("Multi-face scene; max face score tracked per frame.")

            base_rel = 0.48 * quality_factor
            eff_w = base_rel * max(0.15, 1.0 - 0.6 * uncertainty)
            contributions.append(
                ModalityContribution(
                    modality="Video Face Detector",
                    available=True,
                    raw_manipulation_score=round(raw_score, 4),
                    reliability_weight=round(base_rel, 4),
                    effective_weight=round(eff_w, 4),
                    uncertainty=round(uncertainty, 4),
                    signal_direction=_direction_from_score(raw_score, uncertainty),
                    notes=" ".join(notes_parts),
                )
            )
        else:
            reason = (
                "No human faces detected in sampled frames."
                if video_result.status == "no_faces"
                else "Video AI classifier unavailable or produced no face scores."
            )
            contributions.append(
                ModalityContribution(
                    modality="Video Face Detector",
                    available=False,
                    raw_manipulation_score=None,
                    reliability_weight=0.0,
                    effective_weight=0.0,
                    uncertainty=1.0,
                    signal_direction="unavailable",
                    notes=reason,
                )
            )
        limitations.extend(video_result.limitations[:2])

    # 3. Experimental Lip-Sync modality (strictly bounded advisory weight)
    if lipsync_result is not None:
        evaluated.append("Experimental Lip-Sync")
        if lipsync_result.status == "completed" and lipsync_result.zero_lag_correlation is not None:
            r = float(lipsync_result.zero_lag_correlation)
            swm = float(lipsync_result.speech_without_mouth_ratio or 0.0)
            # Map low correlation + high speech-without-mouth into an advisory anomaly score
            if r < 0.15 and swm > 0.30:
                adv_score = 0.68
            elif lipsync_result.best_lag_sec is not None and abs(lipsync_result.best_lag_sec) >= 0.25:
                adv_score = 0.60
            elif r >= 0.35:
                adv_score = 0.25
            else:
                adv_score = 0.50

            contributions.append(
                ModalityContribution(
                    modality="Experimental Lip-Sync Alignment",
                    available=True,
                    raw_manipulation_score=round(adv_score, 4),
                    reliability_weight=0.10,
                    effective_weight=0.08,
                    uncertainty=0.65,
                    signal_direction=_direction_from_score(adv_score, 0.65),
                    notes=(
                        f"Experimental correlation r={r:.2f}, speech-without-mouth={swm:.0%}. "
                        "Advisory only; never decisive on its own."
                    ),
                )
            )
        else:
            contributions.append(
                ModalityContribution(
                    modality="Experimental Lip-Sync Alignment",
                    available=False,
                    raw_manipulation_score=None,
                    reliability_weight=0.0,
                    effective_weight=0.0,
                    uncertainty=1.0,
                    signal_direction="unavailable",
                    notes=f"Experimental lip-sync unavailable ({lipsync_result.status}).",
                )
            )
        limitations.append(
            "Experimental lip-sync analysis uses heuristic landmark-energy correlation rather than a validated SyncNet model."
        )

    # Active AI modalities (excluding experimental-only advisory if no AI detector succeeded)
    active_primary = [
        c
        for c in contributions
        if c.available and "Experimental" not in c.modality and c.effective_weight > 0
    ]
    active_all = [c for c in contributions if c.available and c.effective_weight > 0]

    if not active_primary:
        return FusionDecision(
            outcome=OUTCOME_INCONCLUSIVE,
            evidence_index=None,
            uncertainty_level="High",
            conflict_detected=False,
            conflict_summary=None,
            modalities_evaluated=evaluated,
            contributions=contributions,
            explanation=(
                "No primary AI detection modality produced usable evidence "
                "(e.g., missing faces, unavailable model weights, or unreadable stream). "
                "Per system policy, TRUTHGUARD AI reports Inconclusive rather than guessing."
            ),
            limitations=list(dict.fromkeys(limitations)),
        )

    total_w = sum(c.effective_weight for c in active_all)
    weighted_score = sum(
        (c.raw_manipulation_score or 0.0) * c.effective_weight for c in active_all
    ) / max(total_w, 1e-6)
    avg_uncertainty = sum(
        (c.uncertainty or 0.5) * c.effective_weight for c in active_all
    ) / max(total_w, 1e-6)

    # Check cross-modal conflicts among primary AI detectors
    directions = {c.signal_direction for c in active_primary}
    conflict_detected = "manipulated" in directions and "authentic_consistent" in directions
    conflict_summary: str | None = None

    if conflict_detected:
        manip_mods = [c.modality for c in active_primary if c.signal_direction == "manipulated"]
        auth_mods = [c.modality for c in active_primary if c.signal_direction == "authentic_consistent"]
        conflict_summary = (
            f"Cross-modal disagreement: {', '.join(manip_mods)} indicated manipulation while "
            f"{', '.join(auth_mods)} showed low manipulation indicators. In deepfakes, only one "
            "modality may be forged (e.g., cloned audio over real video, or face-swap over real audio), "
            "or one detector may have a domain mismatch."
        )

    # Determine uncertainty level
    if avg_uncertainty >= 0.65 or conflict_detected:
        uncertainty_level = "High"
    elif avg_uncertainty >= 0.38:
        uncertainty_level = "Moderate"
    else:
        uncertainty_level = "Low"

    # Decision boundaries (conservative to avoid false certainty)
    max_primary_score = max((c.raw_manipulation_score or 0.0) for c in active_primary)
    if conflict_detected:
        # If one primary modality has very strong evidence (>= 0.80) and low uncertainty,
        # flag as Potentially manipulated with explicit single-modality caveat; otherwise Inconclusive.
        strong_manip = [
            c
            for c in active_primary
            if (c.raw_manipulation_score or 0.0) >= 0.80 and (c.uncertainty or 1.0) < 0.45
        ]
        if strong_manip:
            outcome = OUTCOME_MANIPULATED
            explanation = (
                f"Strong manipulation indicators detected in {strong_manip[0].modality} "
                f"(score={strong_manip[0].raw_manipulation_score:.2f}) despite low scores in another modality. "
                "Single-modality synthetic media (such as voice cloning over authentic video) can produce "
                "cross-modal disagreement; manual forensic review is strongly advised."
            )
        else:
            outcome = OUTCOME_INCONCLUSIVE
            explanation = (
                "Primary modalities produced conflicting signals without overwhelming single-modality "
                "certainty. Outcome is marked Inconclusive to avoid an unsupported authenticity claim."
            )
    elif weighted_score >= 0.62 or (max_primary_score >= 0.72 and avg_uncertainty < 0.55):
        outcome = OUTCOME_MANIPULATED
        explanation = (
            f"Combined multimodal evidence index ({weighted_score:.2f}) exceeds manipulation threshold "
            f"with {uncertainty_level.lower()} uncertainty across {', '.join(c.modality for c in active_all)}."
        )
    elif weighted_score <= 0.35 and avg_uncertainty < 0.55:
        outcome = OUTCOME_AUTHENTIC_INDICATORS
        explanation = (
            f"Evaluated detectors yielded low manipulation scores (evidence index={weighted_score:.2f}) "
            f"with {uncertainty_level.lower()} uncertainty. This indicates consistency with authentic media "
            "in the tested domains, not an absolute proof of authenticity."
        )
    else:
        outcome = OUTCOME_INCONCLUSIVE
        explanation = (
            f"Weighted evidence index ({weighted_score:.2f}) or model uncertainty ({avg_uncertainty:.2f}) "
            "falls in the ambiguous zone. Insufficient evidence to classify as manipulated or consistent with authentic media."
        )

    return FusionDecision(
        outcome=outcome,
        evidence_index=round(float(weighted_score), 4),
        uncertainty_level=uncertainty_level,
        conflict_detected=conflict_detected,
        conflict_summary=conflict_summary,
        modalities_evaluated=evaluated,
        contributions=contributions,
        explanation=explanation,
        limitations=list(dict.fromkeys(limitations)),
    )
