import json
import csv
import os
from pathlib import Path

# ======================
# 路径配置
# ======================
JSON_PATH = "/workspace/jca/mer2025/data_preparation/G3P_inference_all_03.json"
CSV_PATH = "/archive/public_data/MER2025_2/track1_train_disdim.csv"
OUTPUT_CSV_PATH = "/workspace/jca/mer2025/data_preparation/G3P_inference_all_03_problematic.csv"

LABEL_SET = {"neutral", "angry", "happy", "sad", "worried", "surprise"}


# ======================
# 工具函数
# ======================
def load_gt_map(csv_path: str) -> dict:
    """name -> discrete label (lowercase)"""
    gt = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"].strip()
            label = row["discrete"].strip().lower()
            gt[name] = label
    return gt


def extract_video_id(video_path: str) -> str:
    """
    从 /.../sample_00000000.mp4 提取 sample_00000000
    """
    base = os.path.basename(video_path)
    if base.lower().endswith(".mp4"):
        return base[:-4]
    return base


def validate_parsed_schema(parsed: dict):
    """
    校验 parsed 是否完整。
    返回 (ok: bool, provide_once: str|None, pred_label: str|None, reason: str|None)
    """
    if not isinstance(parsed, dict):
        return False, None, None, "parsed_not_dict"

    provide_once = parsed.get("provide_answer_once", None)
    pred_label = parsed.get("predicted_label", None)
    evidence = parsed.get("evidence", None)

    if provide_once is None:
        return False, None, None, "missing_provide_answer_once"

    provide_once_str = str(provide_once).strip()
    if provide_once_str not in ("Yes", "No"):
        return False, provide_once_str, None, "invalid_provide_answer_once_value"

    if provide_once_str == "Yes":
        if pred_label is None:
            return False, provide_once_str, None, "missing_predicted_label"
        pred_label_str = str(pred_label).strip().lower()
        if pred_label_str not in LABEL_SET:
            return False, provide_once_str, pred_label_str, "invalid_predicted_label"
        if evidence is None or str(evidence).strip() == "":
            return False, provide_once_str, pred_label_str, "missing_evidence"
        return True, provide_once_str, pred_label_str, None

    # provide_once == "No"
    return True, provide_once_str, None, None


# ======================
# 主逻辑
# ======================
def main():
    json_path = Path(JSON_PATH)
    if not json_path.exists():
        raise FileNotFoundError(f"Input JSON not found: {JSON_PATH}")

    gt_map = load_gt_map(CSV_PATH)
    print(f"✅ Loaded ground truth labels: {len(gt_map)}")

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    print(f"✅ Loaded inference records: {len(results)}")
    print("🔎 Start scanning and exporting problematic cases...")

    # 统计
    stats = {
        "total_records": 0,
        "missing_gt": 0,
        "duplicate_video": 0,

        # 自检（推理结果自身问题）
        "missing_llm_answer": 0,
        "missing_parsed": 0,
        "schema_invalid": 0,
        "inference_failed": 0,

        # 任务层问题
        "provide_no": 0,
        "label_mismatch": 0,

        "kept_problem_records": 0,
    }

    seen = set()
    problematic_rows = []

    for item in results:
        stats["total_records"] += 1

        video_path = item.get("video_path", "")
        video_name = item.get("video_name", "")
        video_id = extract_video_id(video_path) if video_path else ""

        # 去重（避免重复写入）
        if video_path and video_path in seen:
            stats["duplicate_video"] += 1
            # 重复也可以视作问题样本写出（可选）。这里我默认写出，便于你定位数据异常。
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": "",
                "provide_answer_once": "",
                "predicted_label": "",
                "issue_type": "DUPLICATE_VIDEO",
                "error": str(item.get("error")),
                "attempts": item.get("attempts", "")
            })
            continue
        if video_path:
            seen.add(video_path)

        # GT 对齐
        if not video_id or video_id not in gt_map:
            stats["missing_gt"] += 1
            # 你是否想把 missing_gt 也写出？通常建议写出，方便检查文件名/数据集对齐问题。
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": "",
                "provide_answer_once": "",
                "predicted_label": "",
                "issue_type": "MISSING_GT",
                "error": str(item.get("error")),
                "attempts": item.get("attempts", "")
            })
            continue

        gt_label = gt_map[video_id]

        # ======================
        # 先做“推理结果自身完整性检查”
        # ======================
        llm_answer = item.get("llm_answer", None)
        parsed = item.get("parsed", None)
        success = item.get("success", None)
        err = item.get("error", None)
        attempts = item.get("attempts", "")

        # 1) llm_answer 是否为空
        if llm_answer is None or (isinstance(llm_answer, str) and llm_answer.strip() == ""):
            stats["missing_llm_answer"] += 1
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": gt_label,
                "provide_answer_once": "",
                "predicted_label": "",
                "issue_type": "MISSING_LLM_ANSWER",
                "error": str(err),
                "attempts": attempts
            })
            # 注意：缺 llm_answer 不一定代表 parsed 不可用，但你要求检查“是否获得完整 llm_answer”，
            # 所以这里先记录为问题样本，同时继续往下看 parsed 是否还能用于判定任务问题。
            # 不 return/continue，继续检查 parsed。

        # 2) success / error 检查（推理失败）
        if success is not True or (err is not None and str(err).strip() not in ("", "None")):
            # 这类通常是推理/解析失败
            stats["inference_failed"] += 1
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": gt_label,
                "provide_answer_once": "",
                "predicted_label": "",
                "issue_type": "INFERENCE_FAILED",
                "error": str(err),
                "attempts": attempts
            })
            # 推理失败的样本一般也没法做 label mismatch 判断，
            # 但仍然可以尝试从 parsed 判断 provide_once（如果 parsed 存在）。
            # 继续往下走。

        # 3) parsed 是否存在
        if parsed is None:
            stats["missing_parsed"] += 1
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": gt_label,
                "provide_answer_once": "",
                "predicted_label": "",
                "issue_type": "MISSING_PARSED",
                "error": str(err),
                "attempts": attempts
            })
            # 没 parsed 就无法做任务判定，直接继续下一条
            continue

        # 4) parsed schema 校验
        ok, provide_once, pred_label, reason = validate_parsed_schema(parsed)
        if not ok:
            stats["schema_invalid"] += 1
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": gt_label,
                "provide_answer_once": provide_once or "",
                "predicted_label": pred_label or "",
                "issue_type": f"SCHEMA_INVALID:{reason}",
                "error": str(err),
                "attempts": attempts
            })
            # schema 不合法也没法继续做任务判定
            continue

        # ======================
        # 再做“任务层问题判定”
        # ======================
        if provide_once == "No":
            stats["provide_no"] += 1
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": gt_label,
                "provide_answer_once": "No",
                "predicted_label": "",
                "issue_type": "PROVIDE_ONCE_NO",
                "error": str(err),
                "attempts": attempts
            })
            continue

        # provide_once == "Yes"
        # pred_label 已在 validate_parsed_schema 里确保合法且小写
        if pred_label != gt_label:
            stats["label_mismatch"] += 1
            problematic_rows.append({
                "video_path": video_path,
                "video_name": video_name,
                "gt_label": gt_label,
                "provide_answer_once": "Yes",
                "predicted_label": pred_label,
                "issue_type": "LABEL_MISMATCH",
                "error": str(err),
                "attempts": attempts
            })
            continue

        # pred_label == gt_label -> 正常，不输出

    stats["kept_problem_records"] = len(problematic_rows)

    # ======================
    # 写入 CSV
    # ======================
    Path(OUTPUT_CSV_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "video_path",
            "video_name",
            "gt_label",
            "provide_answer_once",
            "predicted_label",
            "issue_type",
            "error",
            "attempts",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(problematic_rows)

    # ======================
    # 打印统计
    # ======================
    print("\n" + "=" * 52)
    print("FINAL STATISTICS (Problem Case Export)")
    print("=" * 52)
    for k, v in stats.items():
        print(f"{k:>24}: {v}")
    print("-" * 52)
    print(f"Output CSV path: {OUTPUT_CSV_PATH}")
    print("=" * 52 + "\n")


if __name__ == "__main__":
    main()
