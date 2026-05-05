from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz"]


def add_magnitude_columns_to_file(input_path: Path, output_path: Path) -> None:
    df = pd.read_csv(input_path)

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        print(f"跳过文件 {input_path.name}，缺少列: {missing_columns}")
        return

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["a_mag"] = np.sqrt(df["ax"] ** 2 + df["ay"] ** 2 + df["az"] ** 2)
    df["g_mag"] = np.sqrt(df["gx"] ** 2 + df["gy"] ** 2 + df["gz"] ** 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"已处理: {input_path} -> {output_path}")


def process_folder(input_dir: Path, output_dir: Path) -> None:
    if not input_dir.exists():
        raise FileNotFoundError(f"输入文件夹不存在: {input_dir}")

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"文件夹 {input_dir} 中没有找到 CSV 文件")
        return

    for csv_file in csv_files:
        output_file = output_dir / csv_file.name
        add_magnitude_columns_to_file(csv_file, output_file)

    print("全部处理完成")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量为 CSV 文件添加 a_mag 和 g_mag 两列")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=".",
        help="输入文件夹路径，默认当前文件夹"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="csv_with_mag",
        help="输出文件夹路径，默认 csv_with_mag"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    process_folder(input_dir, output_dir)


if __name__ == "__main__":
    main()