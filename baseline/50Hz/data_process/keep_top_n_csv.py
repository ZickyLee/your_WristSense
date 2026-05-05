from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def process_csv_files(input_dir: Path, output_dir: Path, n: int) -> None:
    if not input_dir.exists():
        raise FileNotFoundError(f"输入文件夹不存在: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"输入文件夹中没有找到 CSV 文件: {input_dir}")
        return

    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            result = df.head(n)

            output_path = output_dir / csv_file.name
            result.to_csv(output_path, index=False, encoding="utf-8-sig")

            print(f"已处理: {csv_file.name} -> 保留 {len(result)} 行")
        except Exception as e:
            print(f"处理失败: {csv_file.name}，错误: {e}")

    print("全部处理完成")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="保留指定文件夹中所有 CSV 的前 n 行数据")
    parser.add_argument("--input_dir", type=str, required=True, help="输入文件夹路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出文件夹路径")
    parser.add_argument("--n", type=int, required=True, help="保留前 n 行数据，不包括表头")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.n < 0:
        raise ValueError("n 不能小于 0")

    process_csv_files(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        n=args.n,
    )


if __name__ == "__main__":
    main()