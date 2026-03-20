#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_agent.py (FINAL: video-direct CoT generation + video-level concurrency)

Guarantees:
(1) verification_tool sees ONLY controller reasoning chain (no past verifier feedback)
(2) verification_tool receives cropped_clips (step-aware), aligned with controller
(3) controller sees ONLY verifier.feedback, never judge/signal/notes
(4) if verification answer_correctness == Correct -> terminate immediately
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from utils.config import MAX_STEPS, COT_OUTPUT_PRETTY
from utils.io import (
    read_candidate_video_paths,
    read_ground_truth_map,
    get_already_processed_video_names_from_jsonl,
    append_jsonl,
)

from agent.trajectory import create_trajectory, Trajectory
from agent.controller import controller_decide

from tools.temporal_grounding_tool import temporal_grounding
from tools.cropping_tool import crop_video_segment
from tools.verification_tool import run_verification


# =========================================================
# Config: concurrency level
# =========================================================
MAX_WORKERS = 2  # ⚠️ 根据API限流情况调整（建议先 3-4）


# =========================================================
# Global write lock (for JSONL safety)
# =========================================================
write_lock = Lock()


# =========================================================
# Task question
# =========================================================
QUESTION = "Predict the emotion label for the video (choose one label from the allowed set)."


# =========================================================
# Helper: collect cropped clips
# =========================================================
def collect_cropped_clips(traj: Trajectory) -> List[Dict]:
    clips: List[Dict] = []
    for s in traj.steps:
        if s.cropped_clip_path:
            item = {
                "step_id": s.step_id,
                "clip_path": s.cropped_clip_path,
            }
            if s.selected_window:
                item["time_window"] = s.selected_window
            if s.temporal_grounding and len(s.temporal_grounding) > 0:
                item["conf"] = s.temporal_grounding[0][2]
            clips.append(item)
    return clips


# =========================================================
# Helper: trajectory -> text (VERIFIER VIEW ONLY)
# =========================================================
def trajectory_to_text(traj: Trajectory) -> str:
    lines: List[str] = []
    for s in traj.steps:
        lines.append(f"=== Step {s.step_id} ===")
        lines.append("[Controller thought]")
        lines.append(s.thought)
        lines.append(f"[Decision] {s.decision}")

        if s.decision == "search_evidence":
            if s.search_query:
                lines.append(f"[Search query] {s.search_query}")
            if s.selected_window:
                lines.append(f"[Selected window] {s.selected_window}")
            if s.cropped_clip_path:
                lines.append(f"[Cropped clip path] {s.cropped_clip_path}")

        if s.decision == "answer":
            if s.proposed_answer:
                lines.append(f"[Proposed answer] {s.proposed_answer}")

        lines.append("")

    return "\n".join(lines).strip()


# =========================================================
# Helper: resolve correctness
# =========================================================
def _resolve_correctness(verification: Dict) -> str:
    ac = str(verification.get("answer_correctness", "")).strip().lower()
    if ac in ("correct", "incorrect"):
        return ac

    fb = str(verification.get("feedback", "")).strip().lower()
    if fb.startswith("correct"):
        return "correct"
    if fb.startswith("incorrect"):
        return "incorrect"

    return ""


# =========================================================
# Single video processing (UNCHANGED LOGIC)
# =========================================================
def process_video(video_path: str, gt_map: Dict, processed: set):
    video_path = video_path.strip()
    video_name = Path(video_path).name
    video_id = Path(video_name).stem

    if video_name in processed:
        print(f"[SKIP] {video_name} already processed.")
        return

    print(f"\n[START] Processing video: {video_name}")

    try:
        traj = create_trajectory(video_path)

        for step_idx in range(MAX_STEPS):
            print(f"[{video_name}] [STEP {step_idx}] Controller deciding...")

            cropped_clips = collect_cropped_clips(traj)

            decision = controller_decide(
                trajectory=traj,
                question=QUESTION,
                original_video_path=video_path,
                cropped_clips=cropped_clips,
            )

            # ===========================
            # SEARCH
            # ===========================
            if decision.decision == "search_evidence":
                print(f"[{video_name}] [STEP {step_idx}] Search: {decision.search_query}")

                windows = temporal_grounding(
                    query=decision.search_query,
                    video_name=video_name,
                )
                if not windows:
                    raise RuntimeError("Temporal grounding returned no windows.")

                t_start, t_end, conf = windows[0]

                clip_path = crop_video_segment(
                    video_name=video_name,
                    time_window=(t_start, t_end),
                    step_id=step_idx,
                )

                traj.add_step(
                    understanding_summary="",
                    thought=decision.thought,
                    decision="search_evidence",
                    search_query=decision.search_query,
                    temporal_grounding=windows,
                    selected_window=(t_start, t_end),
                    cropped_clip_path=str(clip_path),
                )
                continue

            # ===========================
            # ANSWER
            # ===========================
            if decision.decision == "answer":
                print(
                    f"[{video_name}] [STEP {step_idx}] Answer: "
                    f"{decision.proposed_answer} (conf={decision.confidence:.2f})"
                )

                gt = gt_map.get(video_id)
                if gt is None:
                    raise RuntimeError(f"Ground truth not found for {video_id}")

                step = traj.add_step(
                    understanding_summary="",
                    thought=decision.thought,
                    decision="answer",
                    proposed_answer=decision.proposed_answer,
                    confidence=decision.confidence,
                    verification=None,
                )

                verification = run_verification(
                    question=QUESTION,
                    predicted_answer=decision.proposed_answer,
                    ground_truth=gt,
                    trajectory_text=trajectory_to_text(traj),
                    original_video_path=video_path,
                    cropped_clips=cropped_clips,
                )

                step.verification = {
                    "answer_correctness": verification.get("answer_correctness"),
                    "signal": verification.get("signal"),
                    "judge_notes": verification.get("judge_notes"),
                    "feedback": verification.get("feedback"),
                }

                correctness = _resolve_correctness(step.verification)

                if correctness == "correct":
                    traj.set_final_answer(
                        decision.proposed_answer,
                        step_id=step_idx,
                    )
                    with write_lock:
                        append_jsonl(traj.to_dict(), pretty_out_path=COT_OUTPUT_PRETTY)
                    print(f"[DONE] {video_name} verified correct.")
                    return

                if correctness == "incorrect":
                    print(f"[{video_name}] [STEP {step_idx}] Incorrect → continue.")
                    continue

                print(f"[{video_name}] [STEP {step_idx}] [WARN] Unclear verifier output.")
                continue

            raise RuntimeError(f"Unknown decision: {decision.decision}")

        # Max steps fallback
        if not traj.has_final_answer():
            print(f"[WARN] Max steps reached for {video_name}.")
            traj.meta["terminated_reason"] = "max_steps"
            traj.meta["max_steps"] = MAX_STEPS
            with write_lock:
                append_jsonl(traj.to_dict(), pretty_out_path=COT_OUTPUT_PRETTY)

    except Exception as e:
        print(f"[ERROR] Failed on {video_name}: {e}")
        traceback.print_exc()


# =========================================================
# Main (video-level concurrency)
# =========================================================
def main():
    candidate_videos = read_candidate_video_paths()
    gt_map = read_ground_truth_map()
    processed = set(get_already_processed_video_names_from_jsonl())

    print(f"[INFO] Total candidate videos: {len(candidate_videos)}")
    print(f"[INFO] Already processed: {len(processed)}")
    print(f"[INFO] Using {MAX_WORKERS} concurrent workers")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(process_video, vp, gt_map, processed)
            for vp in candidate_videos
        ]

        for _ in tqdm(as_completed(futures), total=len(futures), desc="CoT Generation", dynamic_ncols=True):
            pass


if __name__ == "__main__":
    main()
