#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 train_data.csv 训练随机森林并保存模型")
    parser.add_argument(
        "--input",
        type=str,
        default="train_data.csv",
        help="训练数据 CSV 文件路径，默认: train_data.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="random_forest_model.joblib",
        help="模型保存路径，默认: random_forest_model.joblib",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="划分验证集比例，默认: 0.2",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="随机种子，默认: 42",
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=300,
        help="随机森林树数量，默认: 300",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="树最大深度，默认: None",
    )
    parser.add_argument(
        "--min_samples_split",
        type=int,
        default=2,
        help="内部节点再划分所需最小样本数，默认: 2",
    )
    parser.add_argument(
        "--min_samples_leaf",
        type=int,
        default=1,
        help="叶子节点最小样本数，默认: 1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {input_path}")

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("输入 CSV 为空，无法训练模型")

    if "label" not in df.columns:
        raise ValueError("输入 CSV 中未找到 label 列")

    # 特征与标签
    X = df.drop(columns=["label"])
    y = df["label"]

    if X.empty:
        raise ValueError("除 label 外没有可用特征列")

    # 检查缺失值
    if X.isnull().any().any():
        raise ValueError("特征中存在缺失值，请先清洗数据")

    if y.isnull().any():
        raise ValueError("label 列中存在缺失值，请先清洗数据")

    # 标签编码
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_encoded,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y_encoded if len(set(y_encoded)) > 1 else None,
    )

    # 构建随机森林
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
        n_jobs=-1,
    )

    # 训练
    model.fit(X_train, y_train)

    # 验证
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)

    print("训练完成")
    print(f"总样本数: {len(df)}")
    print(f"特征维度: {X.shape[1]}")
    print(f"类别数: {len(label_encoder.classes_)}")
    print(f"验证集准确率: {acc:.6f}")
    print("\n分类报告：")
    print(classification_report(
        y_val,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    ))

    # 保存模型、标签编码器、特征列名
    save_obj = {
        "model": model,
        "label_encoder": label_encoder,
        "feature_names": list(X.columns),
    }
    joblib.dump(save_obj, output_path)

    print(f"\n模型已保存到: {output_path}")


if __name__ == "__main__":
    main()