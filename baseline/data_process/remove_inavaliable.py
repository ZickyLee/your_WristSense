from pathlib import Path
import pandas as pd


def remove_event_zero_rows(folder_path: str) -> None:
    """
    删除指定文件夹内所有 CSV 文件中 event == 0 的行
    并直接覆盖原文件
    """
    folder = Path(folder_path)

    if not folder.exists():
        print(f"文件夹不存在: {folder}")
        return

    if not folder.is_dir():
        print(f"这不是一个文件夹: {folder}")
        return

    csv_files = list(folder.rglob("*.csv"))

    if not csv_files:
        print("未找到任何 CSV 文件")
        return

    total_files = 0
    total_deleted_rows = 0

    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)

            if "event" not in df.columns:
                print(f"跳过 {csv_file}，原因: 不存在 event 列")
                continue

            old_count = len(df)

            # 兼容 event 可能被读成字符串或数字
            filtered_df = df[df["event"].astype(str) != "0"]

            new_count = len(filtered_df)
            deleted_count = old_count - new_count

            # 覆盖保存
            filtered_df.to_csv(csv_file, index=False, encoding="utf-8-sig")

            print(f"已处理: {csv_file}")
            print(f"原始行数: {old_count}，删除行数: {deleted_count}，保留行数: {new_count}")
            print("-" * 60)

            total_files += 1
            total_deleted_rows += deleted_count

        except Exception as e:
            print(f"处理失败: {csv_file}")
            print(f"错误信息: {e}")
            print("-" * 60)

    print(f"处理完成，共处理 {total_files} 个 CSV 文件，累计删除 {total_deleted_rows} 行 event=0 的数据。")


if __name__ == "__main__":
    remove_event_zero_rows(r"4")