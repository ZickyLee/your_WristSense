from pathlib import Path
import numpy as np
import pandas as pd
import pywt


INPUT_DIR = Path("4")
OUTPUT_DIR = Path("5")

CHANNEL_COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz", "g_mag", "a_mag"]

RESAMPLE_LENGTH = 64
WAVELET_NAME = "db4"
WAVELET_LEVEL = 3
WAVELET_MODE = "symmetric"


def resample_signal(signal: np.ndarray, target_length: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=float)

    if len(signal) == 0:
        return np.zeros(target_length, dtype=float)
    if len(signal) == 1:
        return np.full(target_length, signal[0], dtype=float)

    old_x = np.linspace(0, 1, num=len(signal))
    new_x = np.linspace(0, 1, num=target_length)
    return np.interp(new_x, old_x, signal)


def extract_stats(coeff: np.ndarray) -> list[float]:
    coeff = np.asarray(coeff, dtype=float)

    mean_val = np.mean(coeff)
    std_val = np.std(coeff)
    energy_val = np.sum(coeff ** 2)
    max_abs_val = np.max(np.abs(coeff))

    return [mean_val, std_val, energy_val, max_abs_val]


def extract_wavelet_features(signal: np.ndarray) -> list[float]:
    coeffs = pywt.wavedec(
        signal,
        wavelet=WAVELET_NAME,
        level=WAVELET_LEVEL,
        mode=WAVELET_MODE
    )

    features = []
    for coeff in coeffs:
        features.extend(extract_stats(coeff))

    return features


def extract_event_features(group_df: pd.DataFrame) -> dict:
    row = {}

    row["event"] = group_df["event"].iloc[0]
    row["label"] = group_df["label"].iloc[0] if "label" in group_df.columns else ""

    all_features = []

    for channel in CHANNEL_COLUMNS:
        signal = pd.to_numeric(group_df[channel], errors="coerce").fillna(0).to_numpy()
        signal = resample_signal(signal, RESAMPLE_LENGTH)
        feats = extract_wavelet_features(signal)
        all_features.extend(feats)

    for i, val in enumerate(all_features):
        row[f"feat_{i:03d}"] = val

    return row


def process_one_csv(csv_path: Path, output_dir: Path) -> None:
    df = pd.read_csv(csv_path)

    required_cols = set(CHANNEL_COLUMNS + ["event"])
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"{csv_path.name} 缺少必要列: {sorted(missing_cols)}")

    df = df.dropna(subset=["event"]).copy()

    if df.empty:
        print(f"跳过空文件: {csv_path.name}")
        return

    result_rows = []
    for event_value, group_df in df.groupby("event", sort=True):
        if len(group_df) == 0:
            continue
        result_rows.append(extract_event_features(group_df))

    if not result_rows:
        print(f"{csv_path.name} 没有可用分组")
        return

    result_df = pd.DataFrame(result_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{csv_path.stem}_wavelet_stats.csv"
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"已处理: {csv_path.name} -> {output_path.name}")
    print(f"输出样本数: {len(result_df)}，每条样本特征数: {len(result_df.columns) - 2}")


def main():
    if not INPUT_DIR.exists():
        print(f"输入文件夹不存在: {INPUT_DIR}")
        return

    csv_files = list(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        print(f"文件夹 {INPUT_DIR} 中没有找到 CSV 文件")
        return

    for csv_file in csv_files:
        try:
            process_one_csv(csv_file, OUTPUT_DIR)
        except Exception as e:
            print(f"处理失败: {csv_file.name}")
            print(f"错误信息: {e}")
            print("-" * 60)

    print("全部处理完成。")


if __name__ == "__main__":
    main()