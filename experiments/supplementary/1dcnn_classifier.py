import random
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset, DataLoader


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CSVDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        features: [N, 128]
        labels:   [N]
        """
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        x = self.features[idx]              # [128]
        x = x.unsqueeze(0)                 # [1, 128]，加通道维
        y = self.labels[idx]
        return x, y


class CNN1DClassifier(nn.Module):
    def __init__(self, input_length: int = 128, num_classes: int = 6):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),   # 128 -> 64

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),   # 64 -> 32

            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)        # [B, 128, 1]
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                  # [B, 128]
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_data(
    train_csv: str,
    test_csv: str,
    feature_dim: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder, StandardScaler]:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    if train_df.shape[1] < feature_dim + 1:
        raise ValueError(f"训练集列数不足，至少需要 {feature_dim + 1} 列")
    if test_df.shape[1] < feature_dim + 1:
        raise ValueError(f"测试集列数不足，至少需要 {feature_dim + 1} 列")

    X_train = train_df.iloc[:, :feature_dim].values
    y_train = train_df.iloc[:, -1].values

    X_test = test_df.iloc[:, :feature_dim].values
    y_test = test_df.iloc[:, -1].values

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, y_train_encoded, X_test_scaled, y_test_encoded, label_encoder, scaler


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 50
) -> None:
    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for features, labels in train_loader:
            features = features.to(device)   # [B, 1, 128]
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * features.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = total_loss / total
        epoch_acc = correct / total

        print(
            f"Epoch [{epoch + 1:03d}/{epochs}] "
            f"Loss: {epoch_loss:.4f} "
            f"Train Acc: {epoch_acc:.4f}"
        )


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    label_encoder: LabelEncoder
) -> None:
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    print("\n========== 测试集评估结果 ==========")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\n========== 混淆矩阵 ==========")
    print(cm)

    print("\n========== 分类报告 ==========")
    target_names = [str(x) for x in label_encoder.classes_]
    print(classification_report(
        all_labels,
        all_preds,
        target_names=target_names,
        digits=4,
        zero_division=0
    ))


def main():
    set_seed(42)

    train_csv = "train_data.csv"
    test_csv = "test_data.csv"

    feature_dim = 128
    batch_size = 32
    learning_rate = 1e-3
    epochs = 50

    model_save_path = "cnn1d_6class_model.pth"
    scaler_save_path = "cnn1d_scaler.save"
    label_encoder_save_path = "cnn1d_label_encoder.save"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")

    X_train, y_train, X_test, y_test, label_encoder, scaler = load_data(
        train_csv=train_csv,
        test_csv=test_csv,
        feature_dim=feature_dim
    )

    num_classes = len(np.unique(y_train))
    print(f"检测到类别数: {num_classes}")
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")

    train_dataset = CSVDataset(X_train, y_train)
    test_dataset = CSVDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = CNN1DClassifier(input_length=feature_dim, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_model(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs
    )

    evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        label_encoder=label_encoder
    )

    torch.save(model.state_dict(), model_save_path)
    joblib.dump(scaler, scaler_save_path)
    joblib.dump(label_encoder, label_encoder_save_path)

    print("\n模型与预处理器已保存：")
    print(model_save_path)
    print(scaler_save_path)
    print(label_encoder_save_path)


if __name__ == "__main__":
    main()