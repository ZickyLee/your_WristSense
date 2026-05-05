#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对特征表 CSV 做数据增强，并保持类别均衡")
    parser.add_argument(
        "--input",
        type=str,
        default="train_data.csv",
        help="输入训练集 CSV，默认 train_data.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="train_data_augmented.csv",
        help="增强后输出 CSV，默认 train_data_augmented.csv",
    )
    parser.add_argument(
        "--multiplier",
        type=float,
        default=2.0,
        help="增强倍数，2.0 表示最终总数据量变为原来的 2 倍，默认 2.0",
    )
    parser.add_argument(
        "--noise_scale",
        type=float,
        default=0.01,
        help="噪声强度，相对于每个特征标准差的比例，默认 0.01",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="随机种子，默认 42",
    )
    return parser.parse_args()


def augment_class_features(
    X_class: np.ndarray,
    n_new: int,
    noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    对单个类别的数据做增强：
    1. 从同类中随机选两个样本
    2. 做线性插值
    3. 加入微小高斯噪声
    """
    n_samples, n_features = X_class.shape

    if n_samples < 2:
        raise ValueError("某个类别样本数少于 2，无法做插值增强")

    feat_std = X_class.std(axis=0, ddof=0)
    feat_std[feat_std == 0] = 1e-8

    new_samples = []

    for _ in range(n_new):
        i, j = rng.choice(n_samples, size=2, replace=True)
        x1 = X_class[i]
        x2 = X_class[j]

        alpha = rng.uniform(0.2, 0.8)
        x_new = alpha * x1 + (1.0 - alpha) * x2

        noise = rng.normal(
            loc=0.0,
            scale=noise_scale * feat_std,
            size=n_features,
        )
        x_new = x_new + noise
        new_samples.append(x_new)

    return np.asarray(new_samples, dtype=np.float64)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {input_path}")

    if args.multiplier < 1.0:
        raise ValueError("multiplier 必须 >= 1.0")

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("输入 CSV 为空")

    if "label" not in df.columns:
        raise ValueError("输入 CSV 中未找到 label 列")

    feature_cols = [col for col in df.columns if col != "label"]
    if not feature_cols:
        raise ValueError("没有找到特征列")

    if df[feature_cols].isnull().any().any():
        raise ValueError("特征列中存在缺失值，请先清洗数据")

    if df["label"].isnull().any():
        raise ValueError("label 列存在缺失值，请先清洗数据")

    rng = np.random.default_rng(args.random_state)

    original_count = len(df)
    target_total = int(round(original_count * args.multiplier))
    n_to_generate = target_total - original_count

    if n_to_generate <= 0:
        df.to_csv(output_path, index=False)
        print("multiplier <= 1，无需增强，已原样保存")
        print(f"输出文件: {output_path}")
        return

    class_counts = df["label"].value_counts().sort_index()
    labels = class_counts.index.tolist()
    n_classes = len(labels)

    print("原始类别分布：")
    for label, count in class_counts.items():
        print(f"  {label}: {count}")

    base_add = n_to_generate // n_classes
    remainder = n_to_generate % n_classes

    augmented_parts = [df]

    for idx, label in enumerate(labels):
        class_df = df[df["label"] == label].copy()
        X_class = class_df[feature_cols].to_numpy(dtype=np.float64)

        add_count = base_add + (1 if idx < remainder else 0)
        if add_count == 0:
            continue

        X_new = augment_class_features(
            X_class=X_class,
            n_new=add_count,
            noise_scale=args.noise_scale,
            rng=rng,
        )

        new_df = pd.DataFrame(X_new, columns=feature_cols)
        new_df["label"] = label
        augmented_parts.append(new_df)

        print(f"类别 {label} 新增 {add_count} 条")

    augmented_df = pd.concat(augmented_parts, axis=0, ignore_index=True)

    augmented_df = augmented_df.sample(
        frac=1.0,
        random_state=args.random_state,
    ).reset_index(drop=True)

    augmented_df.to_csv(output_path, index=False)

    new_counts = augmented_df["label"].value_counts().sort_index()

    print("\n增强完成")
    print(f"原始样本数: {original_count}")
    print(f"增强后样本数: {len(augmented_df)}")
    print(f"输出文件: {output_path}")

    print("\n增强后类别分布：")
    for label, count in new_counts.items():
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()