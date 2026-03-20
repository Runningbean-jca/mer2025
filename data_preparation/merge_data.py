import csv
from pathlib import Path

# ==============================
# 输入文件
# ==============================
CSV_FILES = [
    "/workspace/jca/mer2025/data_preparation/G3P_inference_all_01_problematic.csv",
    "/workspace/jca/mer2025/data_preparation/G3P_inference_all_02_problematic.csv",
    "/workspace/jca/mer2025/data_preparation/G3P_inference_all_03_problematic.csv",
]

# 输出文件
OUTPUT_CSV = "/workspace/jca/mer2025/data_preparation/G3P_inference_all_final_problematic.csv"


# ==============================
# 主逻辑
# ==============================
def main():

    # 用字典做去重
    # key = video_path
    # value = 选中的那条记录
    merged = {}

    total_rows_read = 0

    for csv_file in CSV_FILES:
        path = Path(csv_file)
        if not path.exists():
            print(f"⚠ File not found: {csv_file}")
            continue

        print(f"📂 Reading: {csv_file}")

        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                total_rows_read += 1

                video_path = row["video_path"]
                provide_once = row.get("provide_answer_once", "").strip()

                # 如果这个视频还没出现过
                if video_path not in merged:
                    merged[video_path] = row
                else:
                    # 已存在，检查优先级
                    existing_row = merged[video_path]
                    existing_provide = existing_row.get("provide_answer_once", "").strip()

                    # 优先保留 No
                    if existing_provide != "No" and provide_once == "No":
                        merged[video_path] = row
                    # 否则保留已有记录（不覆盖）

    # ==============================
    # 写入最终 CSV
    # ==============================
    final_records = list(merged.values())

    if len(final_records) == 0:
        print("❌ No records found to write.")
        return

    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = final_records[0].keys()
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(final_records)

    print("\n==============================")
    print("FINAL MERGE COMPLETED")
    print("==============================")
    print(f"Total rows read (3 files): {total_rows_read}")
    print(f"Unique videos retained:   {len(final_records)}")
    print(f"Output file:              {OUTPUT_CSV}")
    print("==============================\n")


if __name__ == "__main__":
    main()
