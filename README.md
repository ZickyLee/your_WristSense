# WristSense：面向可穿戴设备的腕部手势识别（Wrist Gesture Recognition）

把“挥手、画圈、上/下/左/右”等手腕动作变成可被系统理解的指令，是 **IoT 与人机交互（HCI）** 里最自然的一类输入方式：不依赖摄像头、对光照不敏感，适合在运动、通勤、会议等场景实现 **低干扰、低功耗、可随身** 的交互。

本项目将腕部可穿戴传感器的时序采样（`50Hz`）组织为一条可复现的流水线：**数据清洗 → 切窗/切分 → 特征化（128 维）→ 多模型对比 → 评估与可视化**，并提供多个模型家族（传统 ML / 深度学习 / 表格 Transformer）的训练与测试脚本，便于你把它扩展成一个真正“能落地”的手势识别系统。

> 注：本仓库最初来源于课程作业，但已按开源项目方式整理（结构、复现入口、忽略规则等），可以作为一个完整的手势识别基线工程继续演进。

## 你能得到什么

- 一套从原始数据到可训练样本的处理脚本（`baseline/data_process/`，含切分/清洗/过滤等）。
- 多个可对比的分类器实现：
  - **SVM**（`baseline/select_train_test/`）
  - **Random Forest**（`baseline/50Hz/train_test/`）
  - **MLP / 1D-CNN / FT-Transformer**（`experiments/supplementary/`）
- 评估产物：混淆矩阵、分类报告、预测结果导出等（见 `baseline/select_train_test/`）。

## 项目结构（Repo Map）

- `docs/`：报告与说明文档（含数据处理说明）
- `baseline/`：基线方案（数据处理 + 训练/测试）
  - `baseline/data_process/`：数据清洗/切分等脚本与中间结果
  - `baseline/select_train_test/`：SVM 等模型训练/测试与评估产物
  - `baseline/50Hz/`：50Hz 相关数据与训练/测试流程
- `experiments/supplementary/`：补充实验（MLP / 1D-CNN / FT-Transformer 等）

## 快速开始（Reproducible）

### 1) 安装依赖

```bash
pip install -r requirements.txt
```

### 2) 跑一个“端到端”的基线（SVM）

大部分脚本默认读取同目录下的 `train_data.csv` / `test_data.csv`：

```bash
cd baseline/select_train_test
python train_svm_model.py
python test_svm_model.py
```

训练/测试结束后，你可以直接查看混淆矩阵图片：

- `baseline/select_train_test/confusion_matrix.png`
- `baseline/select_train_test/confusion_matrix_normalized.png`

### 3) 50Hz 随机森林（Random Forest）

```bash
cd baseline/50Hz/train_test
python train_random_forest.py --input train_data.csv --output random_forest_model.joblib
python test_random_forest.py --input test_data.csv --model random_forest_model.joblib
```

### 4) 补充实验（深度学习 / Transformer）

```bash
cd experiments/supplementary
python mlp_classifier.py
python 1dcnn_classifier.py
python ft_transformer.py
```

## 数据约定（Data Contract）

为保证各模型实现能“即插即用”，项目约定训练/测试 CSV 满足：

- 特征：默认取前 `128` 列（脚本里会自动截取/重命名）
- 标签：默认取最后一列（或名为 `label` 的列，视脚本而定）

如果你希望接入新的传感器、增加新手势类别或改变采样率，建议优先从 `baseline/data_process/` 的切分与特征脚本开始扩展。

## 版本控制建议（GitHub / LFS）

根目录的 `.gitignore` 默认忽略训练生成的权重/检查点（如 `*.pth`、`*.ckpt`、`*.joblib` 等），避免仓库体积快速膨胀。

- 想提交这些文件：删除 `.gitignore` 里的相关规则，或使用 Git LFS 管理大文件（更推荐）。

