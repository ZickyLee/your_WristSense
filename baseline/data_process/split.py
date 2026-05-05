from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


INPUT_FILE = Path("clean_data.csv")
TRAIN_FILE = Path("train_data.csv")
TEST_FILE = Path("test_data.csv")

TEST_SIZE = 0.2
RANDOM_STATE = 42


def split_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"找不到文件: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    if "label" not in df.columns:
        raise ValueError("数据中缺少 label 列")

    # 特征和标签
    X = df.drop(columns=["label"])
    y = df["label"]

    # 分层划分
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=y
    )

    # 拼回 DataFrame
    train_df = X_train.copy()
    train_df["label"] = y_train

    test_df = X_test.copy()
    test_df["label"] = y_test

    # 保存
    train_df.to_csv(TRAIN_FILE, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_FILE, index=False, encoding="utf-8-sig")

    print("划分完成：")
    print(f"总样本数: {len(df)}")
    print(f"训练集: {len(train_df)}")
    print(f"测试集: {len(test_df)}")
    print("\n训练集类别分布：")
    print(train_df["label"].value_counts())
    print("\n测试集类别分布：")
    print(test_df["label"].value_counts())


if __name__ == "__main__":
    split_dataset()