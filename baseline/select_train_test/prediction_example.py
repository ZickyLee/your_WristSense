
# 使用保存的模型进行预测的示例代码

import joblib
import numpy as np

# 1. 加载模型和标准化器
model = joblib.load('svm_model.pkl')      # 或 'svm_model.joblib'
scaler = joblib.load('scaler.pkl')        # 或 'scaler.joblib'

# 2. 准备新数据（示例）
# X_new = np.array([[feature1, feature2, ...]])  # 形状: (n_samples, n_features)

# 3. 标准化数据
# X_new_scaled = scaler.transform(X_new)

# 4. 预测
# predictions = model.predict(X_new_scaled)           # 预测类别
# probabilities = model.predict_proba(X_new_scaled)   # 预测概率

# print("预测类别:", predictions)
# print("预测概率:", probabilities)

# 5. 批量预测示例
# X_batch = np.array([
#     [1.2, 3.4, 5.6, ...],  # 第1个样本
#     [2.3, 4.5, 6.7, ...],  # 第2个样本
# ])
# X_batch_scaled = scaler.transform(X_batch)
# batch_predictions = model.predict(X_batch_scaled)
# batch_probabilities = model.predict_proba(X_batch_scaled)
