from pathlib import Path
import pandas as pd


INPUT_DIR = Path("mix")
OUTPUT_FILE = Path("mix_data.csv")
RANDOM_STATE = 42


def merge_and_shuffle_csvs(input_dir: Path, output_file: Path, random_state: int = 42) -> None:
    if not input_dir.exists():
        print(f"输入文件夹不存在: {input_dir}")
        return

    if not input_dir.is_dir():
        print(f"输入路径不是文件夹: {input_dir}")
        return

    csv_files = sorted(input_dir.glob("*.csv"))

    if not csv_files:
        print(f"文件夹 {input_dir} 中没有找到任何 CSV 文件")
        return

    all_dfs = []

    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)

            if df.empty:
                print(f"跳过空文件: {csv_file.name}")
                continue

            all_dfs.append(df)
            print(f"已读取: {csv_file.name}，样本数: {len(df)}")

        except Exception as e:
            print(f"读取失败: {csv_file.name}，错误信息: {e}")

    if not all_dfs:
        print("没有可合并的数据")
        return

    merged_df = pd.concat(all_dfs, axis=0, ignore_index=True)

    shuffled_df = merged_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    shuffled_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    print("-" * 60)
    print(f"合并完成，共读取 {len(all_dfs)} 个文件")
    print(f"总样本数: {len(shuffled_df)}")
    print(f"输出文件: {output_file.resolve()}")


if __name__ == "__main__":
    merge_and_shuffle_csvs(INPUT_DIR, OUTPUT_FILE, RANDOM_STATE)