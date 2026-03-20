"""
tools/verification_tool.py (UPDATED: single-call, video-direct)

Responsibilities:
- Evaluate final answer correctness (against ground truth)
- Diagnose reasoning/evidence failure modes
- Provide aligned, non-revealing feedback in ONE model call

Design principles:
- Only verification_tool can see ground truth
- Verification is the ONLY authority on correctness
- Feedback must NOT reveal ground truth or emotion labels
- Feedback must NOT guide the controller toward a specific answer
- Controller will ONLY consume `feedback`, not judgement details
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, TypedDict, Union

from google import genai
from google.genai.types import (
    Content,
    Part,
    Blob,
    HttpOptions,
    GenerateContentConfig,
)

from utils.config import (
    BASE_URL,
    API_KEY,
    MODEL_NAME,
)


# =========================================================
# Clip evidence schema (aligned with controller)
# =========================================================
class ClipEvidence(TypedDict, total=False):
    """
    One cropped clip evidence item.
    """
    step_id: int
    clip_path: str
    time_window: Tuple[float, float]
    conf: float


# =========================================================
# Prompt Template (Single-call Judge + Feedback)
# =========================================================
VERIFICATION_SYSTEM_PROMPT = """
You are an expert evaluator of multimodal reasoning chains for emotion recognition.

You will be given:
- A task question
- The ground truth label (FOR YOUR INTERNAL EVALUATION ONLY)
- The student's predicted answer (one label from the allowed set)
- The student's full multi-step reasoning trajectory (thoughts, decisions, search queries, selected windows, clip paths, and any prior verifier feedback text if present)
- Video evidence:
  * the original full video
  * zero or more cropped clips collected during the trajectory
    (each clip is labeled with which step it came from and its time window if known)

Your job is to do TWO things in ONE call:
(1) JUDGE the answer and the reasoning chain (free-form diagnosis, but structured output)
(2) Produce a SHORT feedback message for the controller (3 sentences total) that is derived from your judgement.

============================================================
CRITICAL SAFETY / NON-REVEALING RULES (MUST FOLLOW)
============================================================

- You MUST internally compare predicted_answer with ground_truth to decide correctness.
- You MUST NOT reveal, hint, or imply the ground truth label.
- You MUST NOT suggest any specific emotion label.
- You MUST NOT include words that directly point to a specific label from the allowed set.
- You MUST NOT provide timestamps, exact locations, or concrete search queries.
- You MUST NOT say "look at t=..." or "search for ..." with a fully-specified query.
- You MAY give high-level guidance about evidence types or scene categories
  (e.g., "earlier speaking segment", "interaction moments", "voice changes", "face visibility"),
  but keep it general enough that it does not reveal the answer.

============================================================
HOW TO EVALUATE (JUDGEMENT)
============================================================

Judge BOTH:
A) Correctness of the predicted answer (Correct vs Incorrect)
B) Quality of the reasoning chain: whether the conclusion is supported by what is observable in the videos
   and whether the chain is logically coherent.

When diagnosing the reasoning chain, you are encouraged to be thorough and concrete.
You may point out issues such as:
- Logical inconsistency: conclusions do not follow from observed evidence
- Evidence misuse: cherry-picking one cue while ignoring conflicting cues
- Missing key evidence: not examining an important modality (face/voice/body/interaction) or not checking other time regions
- Temporal imbalance: focusing on one brief moment without characterizing the rest
- Clip bookkeeping issues: confusing what was observed in which clip/window
- Over-assumption: reasoning includes claims not supported by observable video/audio
- Failure to update after "Incorrect" feedback: continuing the same invalid hypothesis

You SHOULD base judgement on:
- What is directly observable in the full video and the provided clips
- Whether reasoning aligns with those observations
- Whether evidence coverage across time/modalities is sufficient for the conclusion

============================================================
JUDGEMENT OUTPUT (STRUCTURED, BUT DIAGNOSTIC)
============================================================

Return a structured judgement object with:
- answer_correctness: "Correct" | "Incorrect"
- signal:
  - severity: 1 | 2 | 3
    1 = minor weakness; reasoning mostly coherent
    2 = clear weakness; important evidence usage/logic problems
    3 = major failure; strong bias/unsupported reasoning or repeated mistakes
  - failure_mode:
    "confirmation_bias" | "evidence_mismatch" | "insufficient_evidence" | "reasoning_logic" | "other"
    (Use "reasoning_logic" when the core problem is the chain structure/inference, not just missing evidence.)
  - missing_evidence_types: choose any relevant from
    ["face", "voice", "gaze", "posture", "tempo", "interaction", "temporal_coverage"]
- judge_notes:
  A short paragraph (2–6 sentences) where you freely explain what went wrong (or what was done well),
  referencing the reasoning chain and observable evidence patterns, but WITHOUT revealing the answer.

IMPORTANT:
- judge_notes can be more detailed than the final feedback.
- judge_notes must remain descriptive, not a step-by-step instruction list.

============================================================
FEEDBACK OUTPUT (3 SENTENCES, WITH A SUGGESTION)
============================================================

After producing judgement, produce a feedback field that is EXACTLY 3 sentences:

Sentence 1 (Outcome):
- Must start with "Correct." or "Incorrect."

Sentence 2 (One-line cause summary):
- One concise sentence summarizing the MAIN reason for success/failure,
  distilled from your judge_notes.

Sentence 3 (One-line suggestion to the controller):
- Provide ONE actionable suggestion that either:
  (i) improves evidence collection (what type of scene/modality/time coverage to focus on), OR
  (ii) improves reasoning logic using existing evidence (how to structure or balance evidence),
  while respecting the non-revealing rules.
  
Forbidden suggestion style:
- Anything that implies the correct label
- Any precise timestamp
- Any fully specified search query
- Any instruction that directly tells the answer

EXAMPLES OF VALID FEEDBACK: 
- "Incorrect. The reasoning relies heavily on a brief expressive change near the end of the clip, without establishing whether similar patterns appear elsewhere. Earlier portions of the utterance are not characterized in sufficient detail."
- "Incorrect. The conclusion is drawn primarily from facial configuration, while vocal dynamics across the interaction are not described. This leaves uncertainty about whether the interpretation is supported consistently over time."
- "Correct. The reasoning integrates facial, vocal, and temporal cues in a balanced way, and the conclusion is supported by observations across multiple segments of the clip."

============================================================
OUTPUT FORMAT (STRICT JSON ONLY)
============================================================

Return ONLY ONE JSON object, no extra text:

{
  "answer_correctness": "Correct" | "Incorrect",
  "signal": {
    "severity": 1 | 2 | 3,
    "failure_mode": "confirmation_bias" | "evidence_mismatch" | "insufficient_evidence" | "reasoning_logic" | "other",
    "missing_evidence_types": ["face", "voice", "gaze", "posture", "tempo", "interaction", "temporal_coverage"]
  },
  "judge_notes": "2–6 sentence diagnostic paragraph (non-revealing)",
  "feedback": "1-3 sentences as specified"
}
""".strip()


# =========================================================
# Helpers
# =========================================================
def _extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    Robustly extract a JSON object from model output.
    """
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Verifier output does not contain JSON:\n{text}")
        return json.loads(match.group(0))


def _read_video_bytes(video_path: Union[str, Path]) -> bytes:
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")
    return vp.read_bytes()


def _clip_label_text(clip: ClipEvidence) -> str:
    sid = clip.get("step_id", "?")
    tw = clip.get("time_window", None)
    conf = clip.get("conf", None)
    path = clip.get("clip_path", "")
    if tw is not None and isinstance(tw, (tuple, list)) and len(tw) == 2:
        tw_s = f"({tw[0]:.2f}, {tw[1]:.2f})"
    else:
        tw_s = "(unknown)"
    conf_s = f"{float(conf):.3f}" if conf is not None else "n/a"
    return (
        f"[Cropped clip evidence | extracted after step {sid} | "
        f"window={tw_s} | conf={conf_s} | path={path}]"
    )


# =========================================================
# Verification Tool
# =========================================================
class VerificationTool:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        api_key: str = API_KEY,
        base_url: Optional[str] = BASE_URL,
    ):
        if not api_key:
            raise ValueError("API_KEY is required for VerificationTool.")

        self.client = genai.Client(
            api_key=api_key,
            http_options=HttpOptions(base_url=base_url),
        )
        self.model_name = model_name

    def verify(
        self,
        *,
        question: str,
        predicted_answer: str,
        ground_truth: str,
        trajectory_text: str,
        original_video_path: Union[str, Path],
        cropped_clips: Optional[Sequence[ClipEvidence]] = None,
    ) -> Dict[str, Any]:
        """
        Perform verification in ONE model call.
        """
        cropped_clips = list(cropped_clips or [])

        parts: list[Part] = []

        # -------------------------------------------------
        # 1) Original full video
        # -------------------------------------------------
        parts.append(
            Part(
                inline_data=Blob(
                    data=_read_video_bytes(original_video_path),
                    mime_type="video/mp4",
                )
            )
        )

        # -------------------------------------------------
        # 2) Cropped clips (step-aware, sorted)
        # -------------------------------------------------
        for clip in sorted(cropped_clips, key=lambda x: int(x.get("step_id", 10**9))):
            clip_path = clip.get("clip_path")
            if not clip_path:
                continue
            parts.append(Part(text=_clip_label_text(clip)))
            parts.append(
                Part(
                    inline_data=Blob(
                        data=_read_video_bytes(clip["clip_path"]),
                        mime_type="video/mp4",
                    )
                )
            )

        # -------------------------------------------------
        # 3) Textual task + history
        # -------------------------------------------------
        parts.append(
            Part(
                text=f"""
Task question:
{question}

Ground truth (for evaluation only):
{ground_truth}

Predicted answer:
{predicted_answer}

Reasoning and evidence collection history:
{trajectory_text}

Now produce the verification JSON.
""".strip()
            )
        )

        contents = [Content(role="user", parts=parts)]

        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=GenerateContentConfig(
                system_instruction=VERIFICATION_SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )

        if not resp.candidates:
            raise RuntimeError("No response candidates from verifier.")

        # -------------------------------------------------
        # Robust text extraction
        # -------------------------------------------------
        text = ""
        try:
            text = resp.text
        except Exception:
            pass

        if not text:
            try:
                text = resp.candidates[0].content.parts[0].text
            except Exception:
                raise RuntimeError("Verifier response contains no text.")

        result = _extract_json_from_text(text.strip())

        return result


# =========================================================
# Convenience function
# =========================================================
def run_verification(
    *,
    question: str,
    predicted_answer: str,
    ground_truth: str,
    trajectory_text: str,
    original_video_path: Union[str, Path],
    cropped_clips: Optional[Sequence[ClipEvidence]] = None,
) -> Dict[str, Any]:
    tool = VerificationTool()
    return tool.verify(
        question=question,
        predicted_answer=predicted_answer,
        ground_truth=ground_truth,
        trajectory_text=trajectory_text,
        original_video_path=original_video_path,
        cropped_clips=cropped_clips,
    )
