"""
utils/io.py
I/O utilities for:
- reading candidate video list CSV
- reading ground truth CSV
- writing CoT trajectories to output file
"""
from __future__ import annotations
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pandas as pd
from utils.config import (
    CANDIDATE_VIDEO_CSV,
    COT_OUTPUT_JSON,
    COT_OUTPUT_PRETTY,
    GROUND_TRUTH_CSV,
    OUTPUT_DIR,
)

# Helpers
def ensure_parent_dir(path: Path) -> None:
    """Create parent directory if not exists."""
    path.parent.mkdir(parents=True, exist_ok=True)

def _to_jsonable(obj: Any) -> Any:
    """
    Convert dataclass / Path / other common objects to JSON-serializable form.
    """
    if obj is None:
        return None
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj

# 1. Read candidate videos
def read_candidate_video_paths(
    csv_path: Path = CANDIDATE_VIDEO_CSV,
    video_path_col: str = "video_path",
) -> List[str]:
    """
    Read the candidate CSV and return a list of video paths.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Candidate CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if video_path_col not in df.columns:
        raise ValueError(
            f"Missing column '{video_path_col}' in candidate CSV: {csv_path}. "
            f"Got columns: {list(df.columns)}"
        )

    paths = (
        df[video_path_col]
        .dropna()
        .astype(str)
        .map(lambda s: s.strip())
        .tolist()
    )

    # Remove empty strings and duplicates while preserving order
    seen = set()
    cleaned: List[str] = []
    for p in paths:
        if not p:
            continue
        if p in seen:
            continue
        seen.add(p)
        cleaned.append(p)

    return cleaned


# 2. Read ground truth mapping
def read_ground_truth_map(
    csv_path: Path = GROUND_TRUTH_CSV,
    name_col: str = "name",
    label_col: str = "discrete",
) -> Dict[str, str]:
    """
    Read ground truth CSV and return mapping.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground truth CSV not found: {csv_path}")

    # utf-8-sig protects against BOM in header
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    if name_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Ground truth CSV must contain columns '{name_col}' and '{label_col}'. "
            f"Got columns: {list(df.columns)}"
        )

    gt_map: Dict[str, str] = {}

    for raw_name, raw_label in zip(df[name_col], df[label_col]):
        if pd.isna(raw_name) or pd.isna(raw_label):
            continue

        name = str(raw_name).strip()
        label = str(raw_label).strip()
        if not name:
            continue

        # Normalize name:
        # - If name accidentally contains path or suffix, normalize to basename/stem.
        base = Path(name).name          # e.g. sample_00000002 or sample_00000002.mp4
        stem = Path(base).stem          # e.g. sample_00000002

        # Register multiple keys for robustness
        keys = {
            base,
            stem,
            f"{stem}.mp4",
            base.lower(),
            stem.lower(),
            f"{stem}.mp4".lower(),
        }
        for k in keys:
            gt_map[k] = label

    return gt_map


def get_video_name(video_path: Union[str, Path]) -> str:
    """Extract filename from a full video path (with extension)."""
    return Path(video_path).name


def get_video_stem(video_path: Union[str, Path]) -> str:
    """Extract filename stem (without extension)."""
    return Path(video_path).stem


def lookup_ground_truth(
    gt_map: Dict[str, str],
    video_path: Union[str, Path],
) -> Optional[str]:
    """
    Lookup ground truth label for a video path using gt_map.
    Works whether gt_map keys are stored as: - sample_00000002 (stem); - sample_00000002.mp4 (name)
    """
    name = get_video_name(video_path)     # sample_00000002.mp4
    stem = get_video_stem(video_path)     # sample_00000002

    # Try several candidates in priority order
    for k in (stem, name, stem.lower(), name.lower(), f"{stem}.mp4", f"{stem}.mp4".lower()):
        if k in gt_map:
            return gt_map[k]
    return None


def append_pretty_block(
    record: Dict[str, Any],
    out_path: Path,
    indent: int = 4,
) -> None:
    """
    Append one record as a multi-line pretty JSON block + blank line.
    For human reading only (NOT standard JSONL).
    """
    ensure_parent_dir(out_path)
    record = _to_jsonable(record)

    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=indent))
        f.write("\n\n")  # blank line between records for readability

# 3. Write trajectories
def append_jsonl(
    record: Dict[str, Any],
    out_path: Path = COT_OUTPUT_JSON,
    pretty_out_path: Optional[Path] = None,
    pretty_indent: int = 4,
) -> None:
    """
    Append one record as a JSON line (machine-readable).
    Optionally also append a pretty multi-line block for humans.
    """
    ensure_parent_dir(out_path)
    record = _to_jsonable(record)

    # 1) machine JSONL: one line per record
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 2) human pretty file: multi-line + blank line
    if pretty_out_path is not None:
        append_pretty_block(record, pretty_out_path, indent=pretty_indent)


def write_json_list(records: List[Dict[str, Any]], out_path: Path = COT_OUTPUT_JSON) -> None:
    """
    Write full list into one JSON file: [ {...}, {...}, ... ].
    """
    ensure_parent_dir(out_path)
    records = [_to_jsonable(r) for r in records]

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def read_jsonl(out_path: Path = COT_OUTPUT_JSON) -> List[Dict[str, Any]]:
    """
    Read a JSONL file into list of dicts.
    """
    if not out_path.exists():
        return []

    records: List[Dict[str, Any]] = []
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def get_already_processed_video_names_from_jsonl(
    out_path: Path = COT_OUTPUT_JSON,
    video_path_key: str = "video_path",
) -> set:
    """
    For resume mode: scan existing JSONL and return processed video names set.
    """
    processed = set()
    if not out_path.exists():
        return processed

    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                vp = obj.get(video_path_key, "")
                if vp:
                    processed.add(Path(vp).name)
            except Exception:
                # ignore corrupted line
                continue
    return processed

def ensure_output_dirs() -> None:
    """
    Ensure output directory exists.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
