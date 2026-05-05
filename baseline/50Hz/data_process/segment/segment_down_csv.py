from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp", "ax", "ay", "az", "gx", "gy", "gz",
    "a_mag", "g_mag", "label"
]


def moving_average_energy(signal: np.ndarray, window_size: int) -> np.ndarray:
    """
    计算短时能量：signal^2 后做滑动平均
    """
    energy = signal ** 2
    kernel = np.ones(window_size, dtype=float) / window_size
    return np.convolve(energy, kernel, mode="same")


def robust_threshold(signal_energy: np.ndarray, start_k: float = 3.0, end_k: float = 1.5):
    """
    用 median + k * MAD 构造鲁棒阈值
    返回：
        start_th: 动作开始阈值
        end_th: 动作结束阈值
        med: 中位数
        mad: 中位绝对偏差
    """
    med = np.median(signal_energy)
    mad = np.median(np.abs(signal_energy - med))

    if mad < 1e-12:
        mad = np.std(signal_energy) * 0.6745
    if mad < 1e-12:
        mad = 1e-6

    start_th = med + start_k * mad
    end_th = med + end_k * mad
    return start_th, end_th, med, mad


def detect_events(
    df: pd.DataFrame,
    window_size: int = 6,
    start_k: float = 1.2,
    end_k: float = 0.6,
    min_active_length: int = 2,
    min_silence_length: int = 3,
    min_event_len: int = 4,
    a_weight: float = 0.4,
    g_weight: float = 0.6,
):
    a_mag = pd.to_numeric(df["a_mag"], errors="coerce")
    g_mag = pd.to_numeric(df["g_mag"], errors="coerce")

    a_mag = a_mag.interpolate(limit_direction="both").ffill().bfill().to_numpy(dtype=float)
    g_mag = g_mag.interpolate(limit_direction="both").ffill().bfill().to_numpy(dtype=float)

    # 去掉静态基线
    a_dyn = np.abs(a_mag - np.median(a_mag))
    g_dyn = np.abs(g_mag - np.median(g_mag))

    a_energy = moving_average_energy(a_dyn, window_size)
    g_energy = moving_average_energy(g_dyn, window_size)
    total_energy = a_weight * a_energy + g_weight * g_energy

    start_th, end_th, med, mad = robust_threshold(total_energy, start_k=start_k, end_k=end_k)

    n = len(total_energy)
    event = np.zeros(n, dtype=int)

    event_id = 0
    i = 0

    while i < n:
        if i + min_active_length <= n and np.all(total_energy[i:i + min_active_length] > start_th):
            start = i
            j = i + min_active_length
            silence_count = 0

            while j < n:
                if total_energy[j] > end_th:
                    silence_count = 0
                else:
                    silence_count += 1
                    if silence_count >= min_silence_length:
                        break
                j += 1

            end = j - silence_count + 1 if silence_count >= min_silence_length else j

            if end - start >= min_event_len:
                event_id += 1
                event[start:end] = event_id

            i = max(j, i + 1)
        else:
            i += 1

    return event, total_energy, start_th, end_th, med, mad

def unify_label_within_event(df: pd.DataFrame) -> pd.DataFrame:
    """
    若同一个 event 内 label 不同，取出现次数最多的 label
    """
    result = df.copy()

    for event_id in sorted(result["event"].unique()):
        if event_id == 0:
            continue
        mask = result["event"] == event_id
        labels = result.loc[mask, "label"].astype(str)
        if len(labels) == 0:
            continue
        majority_label = labels.mode().iloc[0]
        result.loc[mask, "label"] = majority_label

    return result


def process_one_csv(
    input_path: Path,
    output_path: Path,
    window_size: int,
    start_k: float,
    end_k: float,
    min_active_length: int,
    min_silence_length: int,
    min_event_len: int,
    a_weight: float,
    g_weight: float,
) -> None:
    df = pd.read_csv(input_path)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV 缺少必要列: {missing_cols}")

    result = df.copy()

    event, total_energy, start_th, end_th, med, mad = detect_events(
        result,
        window_size=window_size,
        start_k=start_k,
        end_k=end_k,
        min_active_length=min_active_length,
        min_silence_length=min_silence_length,
        min_event_len=min_event_len,
        a_weight=a_weight,
        g_weight=g_weight,
    )

    result["event"] = event
    result = unify_label_within_event(result)

    final_columns = [
        "timestamp", "ax", "ay", "az", "gx", "gy", "gz",
        "g_mag", "a_mag", "label", "event"
    ]
    result = result[final_columns]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    num_events = len([x for x in np.unique(event) if x != 0])

    print(f"处理完成: {input_path} -> {output_path}")
    print(f"检测到 event 数: {num_events}")
    print(f"energy median = {med:.6f}")
    print(f"energy mad    = {mad:.6f}")
    print(f"start_th      = {start_th:.6f}")
    print(f"end_th        = {end_th:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(description="对单个 CSV 文件进行动作分段，生成 event 列")
    parser.add_argument("--input", type=str, required=True, help="输入 CSV 文件路径")
    parser.add_argument("--output", type=str, default="segmented_output.csv", help="输出 CSV 文件路径")
    parser.add_argument("--window_size", type=int, default=8, help="短时能量滑动窗口长度")
    parser.add_argument("--start_k", type=float, default=2.5, help="开始阈值系数")
    parser.add_argument("--end_k", type=float, default=1.2, help="结束阈值系数")
    parser.add_argument("--min_active_length", type=int, default=4, help="动作开始所需连续高能量点数")
    parser.add_argument("--min_silence_length", type=int, default=4, help="动作结束所需连续低能量点数")
    parser.add_argument("--min_event_len", type=int, default=8, help="最短动作段长度")
    parser.add_argument("--a_weight", type=float, default=0.5, help="a_mag 能量权重")
    parser.add_argument("--g_weight", type=float, default=0.5, help="g_mag 能量权重")
    return parser.parse_args()


def main():
    args = parse_args()

    process_one_csv(
        input_path=Path(args.input),
        output_path=Path(args.output),
        window_size=args.window_size,
        start_k=args.start_k,
        end_k=args.end_k,
        min_active_length=args.min_active_length,
        min_silence_length=args.min_silence_length,
        min_event_len=args.min_event_len,
        a_weight=args.a_weight,
        g_weight=args.g_weight,
    )


if __name__ == "__main__":
    main()