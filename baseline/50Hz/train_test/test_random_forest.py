#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试随机森林模型并输出评估指标")
    parser.add_argument(
        "--model",
        type=str,
        default="random_forest_model.joblib",
        help="训练好的模型文件路径，默认: random_forest_model.joblib",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="test_data.csv",
        help="测试数据 CSV 文件路径，默认: test_data.csv",
    )
    parser.add_argument(
        "--average",
        type=str,
        default="weighted",
        choices=["micro", "macro", "weighted"],
        help="多分类指标平均方式，默认: weighted",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    input_path = Path(args.input)

    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    if not input_path.exists():
        raise FileNotFoundError(f"找不到测试文件: {input_path}")

    # 加载模型
    saved_obj = joblib.load(model_path)
    model = saved_obj["model"]
    label_encoder = saved_obj["label_encoder"]
    feature_names = saved_obj["feature_names"]

    # 读取测试数据
    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("测试 CSV 为空，无法评估")

    if "label" not in df.columns:
        raise ValueError("测试 CSV 中未找到 label 列")

    # 分离特征和标签
    X = df.drop(columns=["label"])
    y_true = df["label"]

    # 检查特征列是否完整
    missing_cols = set(feature_names) - set(X.columns)
    if missing_cols:
        raise ValueError(f"测试数据缺少以下特征列: {sorted(missing_cols)}")

    # 按训练时的特征顺序重排
    X = X[feature_names]

    if X.isnull().any().any():
        raise ValueError("测试特征中存在缺失值，请先清洗数据")

    if y_true.isnull().any():
        raise ValueError("测试标签中存在缺失值，请先清洗数据")

    # 检查测试标签是否都在训练标签中
    unknown_labels = sorted(set(y_true) - set(label_encoder.classes_))
    if unknown_labels:
        raise ValueError(f"测试集中存在训练时未见过的标签: {unknown_labels}")

    # 标签编码
    y_true_encoded = label_encoder.transform(y_true)

    # 预测
    y_pred_encoded = model.predict(X)

    # 计算指标
    acc = accuracy_score(y_true_encoded, y_pred_encoded)
    precision = precision_score(
        y_true_encoded, y_pred_encoded, average=args.average, zero_division=0
    )
    recall = recall_score(
        y_true_encoded, y_pred_encoded, average=args.average, zero_division=0
    )
    f1 = f1_score(
        y_true_encoded, y_pred_encoded, average=args.average, zero_division=0
    )

    cm = confusion_matrix(y_true_encoded, y_pred_encoded)

    # 输出结果
    print("模型测试完成")
    print(f"测试样本数: {len(df)}")
    print(f"平均方式: {args.average}")
    print()
    print(f"Accuracy : {acc:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall   : {recall:.6f}")
    print(f"F1-score : {f1:.6f}")
    print()

    print("分类报告：")
    print(
        classification_report(
            y_true_encoded,
            y_pred_encoded,
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    print("混淆矩阵：")
    print(cm)

    print("\n类别顺序：")
    for idx, name in enumerate(label_encoder.classes_):
        print(f"{idx}: {name}")


if __name__ == "__main__":
    main()