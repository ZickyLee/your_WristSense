# train_ft_transformer.py

import os
import random
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from pytorch_tabular import TabularModel
from pytorch_tabular.config import DataConfig, TrainerConfig, OptimizerConfig
from pytorch_tabular.models import FTTransformerConfig

warnings.filterwarnings("ignore")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def find_prediction_column(pred_df: pd.DataFrame, target_col: str) -> str:
    """
    兼容不同版本 pytorch-tabular 的预测列名。
    你本地当前版本是 label_prediction。
    """
    candidate_cols = [
        f"{target_col}_prediction",  # 例如 label_prediction
        "prediction",
        "predictions",
    ]

    for col in candidate_cols:
        if col in pred_df.columns:
            return col

    for col in pred_df.columns:
        if col.endswith("_prediction"):
            return col

    raise ValueError(
        f"未找到预测标签列，当前列为: {list(pred_df.columns)}"
    )


def main():
    set_seed(42)

    train_csv = "train_data.csv"
    test_csv = "test_data.csv"

    feature_dim = 128
    target_col = "label"

    model_dir = "ft_transformer_model"
    label_encoder_path = "ft_label_encoder.save"
    feature_cols_path = "ft_feature_cols.save"

    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"未找到训练文件: {train_csv}")
    if not os.path.exists(test_csv):
        raise FileNotFoundError(f"未找到测试文件: {test_csv}")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    if train_df.shape[1] < feature_dim + 1:
        raise ValueError(
            f"训练集列数不足，至少需要 {feature_dim + 1} 列，当前为 {train_df.shape[1]} 列"
        )
    if test_df.shape[1] < feature_dim + 1:
        raise ValueError(
            f"测试集列数不足，至少需要 {feature_dim + 1} 列，当前为 {test_df.shape[1]} 列"
        )

    # 只取前128列特征 + 最后一列标签
    X_train = train_df.iloc[:, :feature_dim].copy()
    y_train = train_df.iloc[:, -1].copy()

    X_test = test_df.iloc[:, :feature_dim].copy()
    y_test = test_df.iloc[:, -1].copy()

    # 统一列名，避免原始列名不规范
    feature_cols = [f"feat_{i:03d}" for i in range(feature_dim)]
    X_train.columns = feature_cols
    X_test.columns = feature_cols

    train_df_new = X_train.copy()
    test_df_new = X_test.copy()

    train_df_new[target_col] = y_train.values
    test_df_new[target_col] = y_test.values

    # 标签编码
    le = LabelEncoder()
    train_df_new[target_col] = le.fit_transform(train_df_new[target_col])
    test_df_new[target_col] = le.transform(test_df_new[target_col])

    num_classes = len(le.classes_)

    print("========== 数据检查 ==========")
    print(f"训练集样本数: {len(train_df_new)}")
    print(f"测试集样本数: {len(test_df_new)}")
    print(f"特征维度: {feature_dim}")
    print(f"类别数: {num_classes}")
    print(f"类别标签: {list(le.classes_)}")

    # PyTorch Tabular 配置
    data_config = DataConfig(
        target=[target_col],
        continuous_cols=feature_cols,
        categorical_cols=[],
    )

    trainer_config = TrainerConfig(
        batch_size=64,
        max_epochs=80,
        accelerator="auto",
        early_stopping="valid_loss",
        early_stopping_mode="min",
        early_stopping_patience=10,
        checkpoints="valid_loss",
        checkpoints_mode="min",
        load_best=True,
        seed=42,
    )

    optimizer_config = OptimizerConfig()

    model_config = FTTransformerConfig(
        task="classification",
        learning_rate=1e-3,
        metrics=["accuracy"],
        metrics_prob_input=[False],
        seed=42,

        # FT-Transformer 关键参数
        input_embed_dim=32,
        num_heads=8,
        num_attn_blocks=4,
        attn_dropout=0.1,
        ff_dropout=0.1,
        add_norm_dropout=0.1,
    )

    model = TabularModel(
        data_config=data_config,
        model_config=model_config,
        optimizer_config=optimizer_config,
        trainer_config=trainer_config,
    )

    print("\n========== 开始训练 ==========")
    model.fit(
        train=train_df_new,
        validation=test_df_new,
    )

    print("\n========== 开始预测测试集 ==========")
    pred_df = model.predict(test_df_new)

    pred_label_col = find_prediction_column(pred_df, target_col)
    print(f"检测到预测列: {pred_label_col}")
    print(f"预测结果列: {list(pred_df.columns)}")

    y_true = test_df_new[target_col].values
    y_pred = pred_df[pred_label_col].values

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print("\n========== 测试集评估结果 ==========")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\n========== 混淆矩阵 ==========")
    print(cm)

    print("\n========== 分类报告 ==========")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[str(x) for x in le.classes_],
            digits=4,
            zero_division=0,
        )
    )

    print("\n========== 保存模型 ==========")
    if os.path.exists(model_dir):
        shutil.rmtree(model_dir)

    # inference_only=False 会同时保存更完整的信息，后续继续评估/加载更方便
    model.save_model(model_dir, inference_only=False)
    joblib.dump(le, label_encoder_path)
    joblib.dump(feature_cols, feature_cols_path)

    print(f"模型已保存到: {model_dir}")
    print(f"标签编码器已保存到: {label_encoder_path}")
    print(f"特征列名已保存到: {feature_cols_path}")


if __name__ == "__main__":
    main()