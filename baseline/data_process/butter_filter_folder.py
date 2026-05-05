from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.signal import butter, filtfilt


FILTER_COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz"]


def butter_lowpass_filter(series, cutoff, fs, order):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    if not 0 < normal_cutoff < 1:
        raise ValueError(f"cutoff 必须满足 0 < cutoff < fs/2，当前 cutoff={cutoff}, fs={fs}")

    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, series)


def process_one_csv(input_path: Path, output_path: Path, fs: float, cutoff: float, order: int) -> None:
    df = pd.read_csv(input_path)

    required_cols = ["timestamp", "label"] + FILTER_COLUMNS
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"跳过文件 {input_path.name}，缺少列: {missing_cols}")
        return

    result = df.copy()

    for col in FILTER_COLUMNS:
        result[col] = pd.to_numeric(result[col], errors="coerce")
        result[col] = result[col].interpolate(method="linear", limit_direction="both")
        result[col] = result[col].ffill().bfill()

        if len(result[col]) < max(10, 3 * (order + 1)):
            print(f"跳过文件 {input_path.name} 的列 {col}，数据长度过短，无法稳定滤波")
            continue

        result[col] = butter_lowpass_filter(
            result[col].to_numpy(),
            cutoff=cutoff,
            fs=fs,
            order=order,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"已处理: {input_path.name} -> {output_path}")


def process_folder(input_dir: Path, output_dir: Path, fs: float, cutoff: float, order: int) -> None:
    if not input_dir.exists():
        raise FileNotFoundError(f"输入文件夹不存在: {input_dir}")

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"在文件夹 {input_dir} 下未找到 CSV 文件")
        return

    for csv_file in csv_files:
        output_file = output_dir / csv_file.name
        process_one_csv(csv_file, output_file, fs, cutoff, order)

    print("全部处理完成")


def parse_args():
    parser = argparse.ArgumentParser(description="对文件夹中的 CSV 文件进行巴特沃斯低通滤波")
    parser.add_argument("--input_dir", type=str, default=".", help="输入文件夹路径，默认当前文件夹")
    parser.add_argument("--output_dir", type=str, default="filtered_csv", help="输出文件夹路径")
    parser.add_argument("--fs", type=float, default=50.0, help="采样频率 Hz，默认 50")
    parser.add_argument("--cutoff", type=float, default=8.0, help="低通截止频率 Hz，默认 8")
    parser.add_argument("--order", type=int, default=4, help="巴特沃斯滤波器阶数，默认 4")
    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    process_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        fs=args.fs,
        cutoff=args.cutoff,
        order=args.order,
    )


if __name__ == "__main__":
    main()