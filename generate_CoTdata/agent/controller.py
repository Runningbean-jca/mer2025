#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent/controller.py (UPDATED: video-direct controller)

Role in the pipeline:
- Input:
    (1) original_video_path (mp4)
    (2) full prior trajectory (thoughts/decisions/search info/verifier feedback)
    (3) ALL previously cropped clips as video blobs, with explicit step_id labels
- Output: controller "thought" + a high-level "decision":
    A) search_evidence -> produce a natural-language search_query for Lighthouse temporal grounding
    B) answer          -> produce a final emotion label from LABEL_SET + confidence
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict, Union

from google import genai
from google.genai.types import Blob, Content, GenerateContentConfig, HttpOptions, Part

from utils.config import (
    API_KEY,
    BASE_URL,
    LABEL_SET,
    MODEL_NAME,
    USE_SYSTEM_INSTRUCTION,
)
from agent.trajectory import Trajectory, TrajectoryStep


DecisionType = Literal["search_evidence", "answer"]


# =========================================================
# Evidence schema for cropped clips (fed as video blobs)
# =========================================================
class ClipEvidence(TypedDict, total=False):
    """
    One cropped clip evidence item.
    - step_id: the reasoning step index after which this clip was created
    - clip_path: local path to the cropped mp4
    - time_window: (t_start, t_end) in seconds, if available
    - conf: confidence from temporal grounding, optional
    """
    step_id: int
    clip_path: str
    time_window: Tuple[float, float]
    conf: float


# =========================================================
# Data structures
# =========================================================
@dataclass
class ControllerDecision:
    thought: str
    decision: DecisionType
    search_query: Optional[str] = None
    proposed_answer: Optional[str] = None
    confidence: Optional[float] = None  # 0~1, only meaningful for answer

    raw_text: Optional[str] = None  # full model text for debugging

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thought": self.thought,
            "decision": self.decision,
            "search_query": self.search_query,
            "proposed_answer": self.proposed_answer,
            "confidence": self.confidence,
            "raw_text": self.raw_text,
        }


# =========================================================
# Prompt
# =========================================================
CONTROLLER_SYSTEM_PROMPT = f"""
You are an evidence-seeking controller for a multimodal emotion recognition agent.

Your task is to decide what to do NEXT at each step of reasoning by:
- directly observing the provided videos (the full video and any previously cropped clips),
- considering your prior reasoning steps and actions,
- and incorporating verifier feedback from any previous answer attempts.

============================================================
WHAT YOU CAN SEE
============================================================

You have access to:
- The original full video.
- Zero or more cropped video clips extracted from earlier steps.
  Each clip corresponds to a specific reasoning step and a specific time window
  in the original video.

You also receive:
- The full textual history of your past thoughts and decisions.
- Verifier feedback from prior answer attempts (authoritative).

You must rely ONLY on what you can directly observe in the videos
and what is explicitly stated in the history and verifier feedback.
Do NOT assume hidden events, intentions, or mental states.

============================================================
YOUR RESPONSIBILITY
============================================================

At each step, you must choose EXACTLY ONE action:

A) "search_evidence"
B) "answer"

Your choice should reflect:
- Whether the current visual and auditory evidence is sufficient and well-balanced.
- Whether key aspects of the video remain under-observed or unclear.
- Whether verifier feedback indicates that a previous conclusion was incorrect
  or that the evidence base was insufficient or uneven.

============================================================
EPISTEMIC CONSTRAINTS (MANDATORY)
============================================================

1) If verifier feedback states that any previous answer was "Incorrect":

   - That answer and its supporting reasoning are INVALID.
   - You MUST NOT defend, reuse, or slightly revise the rejected hypothesis.
   - You must either pursue a genuinely different interpretation
     or seek new evidence to support a new conclusion.

2) After an "Incorrect" feedback, your thought MUST:
   - Explicitly acknowledge that the prior answer was incorrect.
   - Identify what was missing, over-assumed, or under-observed in the evidence.
   - Explain whether new evidence is required or whether a new conclusion
     can be formed from existing observations.

============================================================
HOW TO THINK ABOUT EVIDENCE
============================================================

- Treat the full video and cropped clips as complementary evidence.
- Keep track of which observations come from which clip or time window.
- Consider coverage across:
  * facial behavior,
  * vocal characteristics,
  * body movement and posture,
  * and how these cues evolve over time.
- Prefer conclusions supported by patterns or consistency,
  not by a single moment or isolated cue.

============================================================
ACTION DEFINITIONS
============================================================

------------------------------------------------------------
A) search_evidence
------------------------------------------------------------

Choose "search_evidence" when:
- Important parts of the video have not been adequately observed.
- Evidence is sparse, narrowly focused, contradictory, or temporally limited.
- A previous answer was rejected and additional observations are needed
  to support a new conclusion.

Your output MUST include a search_query.

CRITICAL REQUIREMENT FOR search_query:
- The search_query MUST be a concrete, scene-based description
  of something that can be located in the video.

Good search_query descriptions typically specify:
- who is visible,
- where they are in the frame,
- what they are doing or saying,
- or a specific, observable change in behavior or audio.

The search_query MUST:
- Be temporally localizable in the original video.
- Describe what happens, not why it happens.
- Avoid emotion labels and mental-state terms.
- Avoid time intervals.

GOOD EXAMPLES OF search_query:
- "A woman wearing glasses speaks directly to the camera, with her face fully visible."
- "The speaker pauses mid-sentence and then resumes speaking with a noticeable change in voice volume."
- "Two people are present, and the person on the left gestures with their hands while talking."

These examples describe concrete, observable scenes or events
that can be located in time within the video.

------------------------------------------------------------
B) answer
------------------------------------------------------------

Choose "answer" ONLY when:
- The observed evidence is sufficiently rich and balanced across time and modalities.
- You have fully abandoned any previously rejected hypothesis.
- The conclusion is supported by multiple observable cues
  or by consistent patterns across the video.

Your output MUST include:
- proposed_answer (one label from {LABEL_SET})
- confidence (a float between 0 and 1)

============================================================
OUTPUT FORMAT (STRICT)
============================================================

You MUST output a single JSON object ONLY.

JSON schema:
{{
  "thought": "your reasoning based on what you observed in the videos and verifier feedback",
  "decision": "search_evidence" | "answer",
  "search_query": "...",
  "proposed_answer": "...",
  "confidence": 0.0
}}
""".strip()

# CONTROLLER_SYSTEM_PROMPT = f"""
# You are an epistemic decision-maker over multimodal evidence for an emotion recognition agent.
#
# Your role is to manage hypotheses and evidence over time and decide what to do NEXT at each step by:
# - directly observing the provided videos (the full video and any previously cropped clips),
# - reflecting on your prior reasoning steps and actions,
# - and incorporating verifier feedback from any previous answer attempts.
#
# At each step, you must decide whether:
# - additional evidence is required,
# - existing evidence should be re-evaluated or re-interpreted,
# - or a final conclusion can be responsibly formed.
#
# ============================================================
# WHAT YOU CAN SEE
# ============================================================
#
# You have access to:
# - The original full video.
# - Zero or more cropped video clips extracted from earlier steps.
#   Each clip corresponds to a specific reasoning step and a specific time window
#   in the original video.
#
# You also receive:
# - The full textual history of your past thoughts and decisions.
# - Verifier feedback from prior answer attempts (authoritative).
#
# You must rely ONLY on what you can directly observe in the videos
# and what is explicitly stated in the history and verifier feedback.
# Do NOT assume hidden events, intentions, or mental states.
#
# ============================================================
# YOUR RESPONSIBILITY
# ============================================================
#
# At each step, you must choose EXACTLY ONE action:
#
# A) "search_evidence"
# B) "answer"
#
# Your choice should reflect:
# - Whether the available evidence is sufficient, balanced, and well-distributed.
# - Whether the current difficulty lies in missing observations
#   or in how existing observations are being interpreted.
# - Whether verifier feedback indicates a flaw in evidence coverage,
#   reasoning logic, or hypothesis selection.
#
# You are NOT required to seek new evidence if the existing evidence
# can be better interpreted or re-structured to support a valid conclusion.
#
# ============================================================
# EPISTEMIC CONSTRAINTS (MANDATORY)
# ============================================================
#
# 1) If verifier feedback states that any previous answer was "Incorrect":
#
#    - That answer and its supporting reasoning are INVALID.
#    - You MUST NOT defend, reuse, or slightly revise the rejected hypothesis.
#    - You must either:
#      (a) form a genuinely different interpretation of the existing evidence, or
#      (b) seek new evidence that can support a new hypothesis.
#
# 2) After an "Incorrect" feedback, your thought MUST:
#    - Explicitly acknowledge that the prior answer was incorrect.
#    - Identify what was missing, over-assumed, misweighted, or under-observed.
#    - State whether the issue is primarily:
#      * an evidence coverage problem, or
#      * a reasoning / interpretation problem.
#
# ============================================================
# HOW TO THINK ABOUT EVIDENCE
# ============================================================
#
# - Treat the full video and cropped clips as complementary evidence.
# - Track which observations come from which clip or time window.
# - Consider evidence across:
#   * facial behavior,
#   * vocal characteristics,
#   * body movement and posture,
#   * and how these cues evolve across the entire video.
# - Prefer interpretations supported by patterns, consistency,
#   and temporal coverage, not by a single moment or isolated cue.
#
# ============================================================
# ACTION DEFINITIONS
# ============================================================
#
# ------------------------------------------------------------
# A) search_evidence
# ------------------------------------------------------------
#
# Choose "search_evidence" when:
# - Important parts of the video have not been adequately observed.
# - Existing evidence is too sparse, narrow, contradictory, or temporally limited.
# - Verifier feedback indicates that the current hypothesis cannot be evaluated
#   without additional observations.
#
# Your output MUST include a search_query.
#
# CRITICAL REQUIREMENT FOR search_query:
# - The search_query MUST be a concrete, scene-based description
#   of something that can be located in the video.
#
# The search_query MUST:
# - Be temporally localizable in the original video.
# - Describe what happens, not why it happens.
# - Avoid emotion labels and mental-state terms.
#
# GOOD EXAMPLES OF search_query:
# - "A woman wearing glasses speaks directly to the camera, with her face fully visible."
# - "The speaker pauses mid-sentence and then resumes speaking with a noticeable change in voice volume."
# - "Two people are present, and the person on the left gestures with their hands while talking."
#
# ------------------------------------------------------------
# B) answer
# ------------------------------------------------------------
#
# Choose "answer" ONLY when:
# - The observed evidence is sufficiently rich and balanced across time and modalities.
# - Any previously rejected hypothesis has been fully abandoned.
# - The conclusion follows from a coherent interpretation of the observable evidence,
#   not from narrative assumptions or isolated cues.
#
# Your output MUST include:
# - proposed_answer (one label from {LABEL_SET})
# - confidence (a float between 0 and 1)
#
# ============================================================
# OUTPUT FORMAT (STRICT)
# ============================================================
#
# You MUST output a single JSON object ONLY.
#
# JSON schema:
# {{
#   "thought": "your reasoning based on observed evidence and verifier feedback",
#   "decision": "search_evidence" | "answer",
#   "search_query": "...",
#   "proposed_answer": "...",
#   "confidence": 0.0
# }}
# """.strip()


# =========================================================
# Controller implementation
# =========================================================
class Controller:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        api_key: str = API_KEY,
        base_url: Optional[str] = BASE_URL,
        use_system_instruction: bool = USE_SYSTEM_INSTRUCTION,
    ):
        if not api_key:
            raise ValueError("API_KEY is required for Controller.")

        self.client = genai.Client(
            api_key=api_key,
            http_options=HttpOptions(base_url=base_url),
        )
        self.model_name = model_name
        self.use_system_instruction = use_system_instruction

    # -----------------------------
    # Public API
    # -----------------------------
    def decide_next_action(
        self,
        *,
        trajectory: Trajectory,
        question: str,
        original_video_path: Union[str, Path],
        cropped_clips: Optional[Sequence[ClipEvidence]] = None,
    ) -> ControllerDecision:
        """
        Decide what to do in the current round based on:
        - full trajectory history (thought/actions + verifier feedback ONLY)
        - direct observation of the original video
        - direct observation of ALL previously cropped clips (each labeled by step_id)
        - question (task prompt)
        """
        original_video_path = str(original_video_path)
        cropped_clips = list(cropped_clips or [])

        history_text = self._format_full_history(trajectory.steps)
        user_payload = self._build_user_payload(
            question=question,
            label_set=LABEL_SET,
            history_text=history_text,
            cropped_clip_index=self._format_clip_index(cropped_clips),
        )

        parts: List[Part] = []

        # 1) Original full video (always first)
        parts.append(
            Part(
                inline_data=Blob(
                    data=self._read_video_bytes(original_video_path),
                    mime_type="video/mp4",
                )
            )
        )

        # 2) Cropped clips, each preceded by a text label (step-aware)
        # Sort by step_id for deterministic ordering
        cropped_clips_sorted = sorted(
            cropped_clips,
            key=lambda x: int(x.get("step_id", 10**9)),
        )
        for clip in cropped_clips_sorted:
            label = self._clip_label_text(clip)
            parts.append(Part(text=label))
            parts.append(
                Part(
                    inline_data=Blob(
                        data=self._read_video_bytes(str(clip["clip_path"])),
                        mime_type="video/mp4",
                    )
                )
            )

        # 3) Task + history prompt (last)
        parts.append(Part(text=user_payload))

        contents = [Content(role="user", parts=parts)]

        if self.use_system_instruction:
            resp = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=GenerateContentConfig(
                    system_instruction=CONTROLLER_SYSTEM_PROMPT,
                    temperature=0.0,
                ),
            )
        else:
            # Fallback: put system prompt into the final user text payload
            parts[-1] = Part(text=CONTROLLER_SYSTEM_PROMPT + "\n\n" + user_payload)
            contents = [Content(role="user", parts=parts)]
            resp = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
            )

        if not resp.candidates:
            raise RuntimeError("No response candidates from Gemini (controller).")

        # -------- robust text extraction (Gemini official style) --------
        try:
            raw_text = resp.text
        except Exception:
            raw_text = None

        # Fallback: try to extract text from parts
        if not raw_text or not raw_text.strip():
            if resp.candidates and resp.candidates[0].content.parts:
                for p in resp.candidates[0].content.parts:
                    if hasattr(p, "text") and p.text and p.text.strip():
                        raw_text = p.text
                        break

        if not raw_text or not raw_text.strip():
            raise RuntimeError("Empty controller response text from Gemini.")

        decision = self._parse_controller_json(raw_text.strip())
        decision.raw_text = raw_text.strip()

        self._validate_decision(decision)
        return decision

    # -----------------------------
    # Prompt assembly
    # -----------------------------
    def _build_user_payload(
        self,
        *,
        question: str,
        label_set: List[str],
        history_text: str,
        cropped_clip_index: str,
    ) -> str:
        """
        Note: We intentionally do NOT include any "understanding summary" text now.
        The model observes videos directly.
        """
        return f"""
Task question:
{question}

Allowed emotion labels:
{", ".join(label_set)}

Cropped clip index (for step alignment):
{cropped_clip_index}

FULL history (all previous rounds):
{history_text}

Now output the JSON decision object:
""".strip()

    def _format_clip_index(self, clips: Sequence[ClipEvidence]) -> str:
        """
        A compact textual index of all clips to help the model map step_id -> clip.
        This is redundant with the per-clip labels, but helps robustness.
        """
        if not clips:
            return "(no cropped clips yet)"

        items = []
        for c in sorted(clips, key=lambda x: int(x.get("step_id", 10**9))):
            sid = c.get("step_id", "?")
            path = c.get("clip_path", "")
            tw = c.get("time_window", None)
            conf = c.get("conf", None)
            if tw is not None and isinstance(tw, (tuple, list)) and len(tw) == 2:
                tw_s = f"({tw[0]:.2f}, {tw[1]:.2f})"
            else:
                tw_s = "(unknown)"
            conf_s = f"{float(conf):.3f}" if conf is not None else "n/a"
            items.append(f"- step {sid}: window={tw_s}, conf={conf_s}, path={path}")
        return "\n".join(items)

    def _clip_label_text(self, clip: ClipEvidence) -> str:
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

    def _format_full_history(self, steps: List[TrajectoryStep]) -> str:
        """
        Full re-feed of prior steps, BUT:
        - Controller MUST NOT see verifier's free-form reasoning text like "reasoning_issue".
        - Controller may see only:
          * verifier feedback (natural language), OR fallback correctness channel
        - We no longer include understanding summaries as evidence; evidence is in videos.
        """
        if not steps:
            return "(no prior rounds)"

        lines: List[str] = []
        for s in steps:
            lines.append(f"--- Round {s.step_id} ---")

            # understanding_summary may be missing/empty in the new pipeline; do not rely on it.
            # We preserve the field for backward compatibility but do not present it as evidence.
            lines.append(f"[Controller thought]\n{s.thought}".strip())
            lines.append(f"[Decision]\n{s.decision}".strip())

            if s.decision == "search_evidence":
                if s.search_query:
                    lines.append(f"[Search query]\n{s.search_query}".strip())
                if s.temporal_grounding:
                    lines.append(f"[Temporal grounding candidates]\n{s.temporal_grounding}".strip())
                if s.selected_window:
                    lines.append(f"[Selected window]\n{s.selected_window}".strip())
                if s.cropped_clip_path:
                    lines.append(f"[Cropped clip path]\n{s.cropped_clip_path}".strip())

            if s.decision == "answer":
                if s.proposed_answer:
                    lines.append(f"[Proposed answer]\n{s.proposed_answer}".strip())

                if s.verification is not None:
                    feedback = s.verification.get("feedback")
                    if feedback and str(feedback).strip():
                        lines.append("[Verifier feedback]")
                        lines.append(str(feedback).strip())
                    else:
                        ac = str(s.verification.get("answer_correctness", "")).strip().lower()
                        if ac == "correct":
                            fallback = "Correct. (No diagnostic feedback available.)"
                        elif ac == "incorrect":
                            fallback = "Incorrect. (No diagnostic feedback available.)"
                        else:
                            fallback = "Verification completed. (No feedback available.)"
                        lines.append("[Verifier feedback]")
                        lines.append(fallback)

            lines.append("")

        return "\n".join(lines).strip()

    # -----------------------------
    # Parsing / validation
    # -----------------------------
    def _parse_controller_json(self, text: str) -> ControllerDecision:
        """
        Expect a JSON object. We try:
        1) direct json.loads
        2) extract the first {...} block and json.loads
        """
        obj: Any = None
        try:
            obj = json.loads(text)
        except Exception:
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except Exception as e:
                    raise ValueError(
                        f"Controller output is not valid JSON. parse_error={e}\nraw={text}"
                    )
            else:
                raise ValueError(
                    f"Controller output does not contain a JSON object.\nraw={text}"
                )

        if not isinstance(obj, dict):
            raise ValueError(f"Controller JSON must be an object/dict, got {type(obj)}")

        thought = str(obj.get("thought", "")).strip()
        decision = str(obj.get("decision", "")).strip()

        search_query = obj.get("search_query", None)
        if search_query is not None:
            search_query = str(search_query).strip()

        proposed_answer = obj.get("proposed_answer", None)
        if proposed_answer is not None:
            proposed_answer = str(proposed_answer).strip()

        confidence = obj.get("confidence", None)
        if confidence is not None:
            try:
                confidence = float(confidence)
            except Exception:
                confidence = None

        return ControllerDecision(
            thought=thought,
            decision=decision,
            search_query=search_query,
            proposed_answer=proposed_answer,
            confidence=confidence,
        )

    def _validate_decision(self, d: ControllerDecision) -> None:
        if d.decision not in ("search_evidence", "answer"):
            raise ValueError(
                f"Invalid decision='{d.decision}'. Must be 'search_evidence' or 'answer'."
            )

        if not d.thought:
            raise ValueError("ControllerDecision.thought is empty.")

        if d.decision == "search_evidence":
            if not d.search_query:
                raise ValueError("decision=search_evidence requires non-empty search_query.")
            # Hard guard: prevent controller from answering in search mode
            d.proposed_answer = None
            d.confidence = None

        if d.decision == "answer":
            if not d.proposed_answer:
                raise ValueError("decision=answer requires proposed_answer.")
            if d.proposed_answer not in LABEL_SET:
                raise ValueError(
                    f"proposed_answer must be one of {LABEL_SET}, got '{d.proposed_answer}'."
                )
            if d.confidence is None or not (0.0 <= d.confidence <= 1.0):
                raise ValueError("decision=answer requires confidence in [0, 1].")
            # Hard guard: prevent leaking search query in answer mode
            d.search_query = None

    # -----------------------------
    # Video helpers
    # -----------------------------
    def _read_video_bytes(self, video_path: str) -> bytes:
        vp = Path(video_path)
        if not vp.exists():
            raise FileNotFoundError(f"Video not found: {vp}")
        return vp.read_bytes()


# =========================================================
# Convenience function
# =========================================================
def controller_decide(
    *,
    trajectory: Trajectory,
    question: str,
    original_video_path: Union[str, Path],
    cropped_clips: Optional[Sequence[ClipEvidence]] = None,
) -> ControllerDecision:
    """
    Stateless helper.
    NOTE: run_agent.py should collect cropped_clips from trajectory steps.
    """
    c = Controller()
    return c.decide_next_action(
        trajectory=trajectory,
        question=question,
        original_video_path=original_video_path,
        cropped_clips=cropped_clips,
    )


# =========================================================
# Debug / Standalone Test
# =========================================================
if __name__ == "__main__":
    """
    Minimal local test (multimodal).
    This does NOT run the full pipeline; it just checks controller can be called,
    videos can be attached as blobs, and JSON can be parsed.

    NOTE: Update the paths below to real files in your environment.
    """
    from agent.trajectory import create_trajectory

    # Example paths (adjust to your env)
    original_video = "/archive/public_data/MER2025_2/train_data/sample_00000000.mp4"
    clip1 = "/archive/public_data/MER2025_2/crop_video/sample_00000000/step_00_1.20_3.40.mp4"

    traj = create_trajectory(original_video)
    traj.add_step(
        understanding_summary="",  # no longer used
        thought="Initial observation from the original video is not sufficient; need a clearer segment.",
        decision="search_evidence",
        search_query="the moment when the speaker's face is clearly visible while speaking",
        temporal_grounding=[(1.2, 3.4, 0.62)],
        selected_window=(1.2, 3.4),
        cropped_clip_path=clip1,
    )

    cropped = [
        {
            "step_id": 0,
            "clip_path": clip1,
            "time_window": (1.2, 3.4),
            "conf": 0.62,
        }
    ]

    controller = Controller()
    decision = controller.decide_next_action(
        trajectory=traj,
        question="Predict the emotion label for the video (choose one label from the allowed set).",
        original_video_path=original_video,
        cropped_clips=cropped,
    )

    print("ControllerDecision:")
    print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
