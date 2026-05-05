#!/usr/bin/env python3
"""
SVM模型训练程序
使用train_data.csv训练SVM模型并保存模型参数
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib
import json
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess_data(file_path):
    """加载和预处理数据"""
    print("正在加载训练数据...")
    df = pd.read_csv(file_path)
    
    # 分离特征和标签
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    print(f"数据形状: {X.shape}")
    print(f"特征数量: {X.shape[1]}")
    print(f"样本数量: {X.shape[0]}")
    print(f"标签类别: {np.unique(y)}")
    print(f"类别分布: {pd.Series(y).value_counts().to_dict()}")
    
    return X, y


def train_svm_model(X, y):
    """训练SVM模型"""
    print("\n" + "="*60)
    print("开始训练SVM模型...")
    print("="*60)
    
    # 1. 标准化特征
    print("\n1. 标准化特征...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"   标准化完成")
    
    # 2. 创建SVM模型
    print("\n2. 创建SVM模型...")
    svm_model = SVC(
        kernel='rbf',           # RBF核函数
        C=1.0,                  # 正则化参数
        gamma='scale',          # 核函数系数
        random_state=42,        # 随机种子
        probability=True,       # 启用概率估计
        cache_size=500,         # 缓存大小(MB)
        verbose=True            # 显示训练过程
    )
    
    # 显示模型参数
    print("   模型参数:")
    print(f"   - kernel: {svm_model.kernel}")
    print(f"   - C: {svm_model.C}")
    print(f"   - gamma: {svm_model.gamma}")
    print(f"   - probability: {svm_model.probability}")
    
    # 3. 训练模型
    print("\n3. 训练SVM模型（这可能需要一些时间）...")
    svm_model.fit(X_scaled, y)
    print("   模型训练完成！")
    
    # 4. 显示模型信息
    print("\n4. 模型信息:")
    print(f"   - 支持向量数量: {svm_model.n_support_}")
    print(f"   - 每类支持向量数: {svm_model.n_support_}")
    print(f"   - 总支持向量数: {sum(svm_model.n_support_)}")
    print(f"   - 类别数: {len(svm_model.classes_)}")
    print(f"   - 类别标签: {svm_model.classes_}")
    
    return svm_model, scaler


def evaluate_on_training_data(model, scaler, X, y):
    """在训练集上评估模型"""
    print("\n" + "="*60)
    print("在训练集上评估模型性能...")
    print("="*60)
    
    # 标准化
    X_scaled = scaler.transform(X)
    
    # 预测
    y_pred = model.predict(X_scaled)
    
    # 计算准确率
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
    
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, average='macro')
    recall = recall_score(y, y_pred, average='macro')
    f1 = f1_score(y, y_pred, average='macro')
    
    print(f"\n训练集性能:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f} (macro)")
    print(f"  Recall:    {recall:.4f} (macro)")
    print(f"  F1-Score:  {f1:.4f} (macro)")
    
    print("\n详细分类报告:")
    print(classification_report(y, y_pred))
    
    return {
        'accuracy': accuracy,
        'precision_macro': precision,
        'recall_macro': recall,
        'f1_macro': f1
    }


def save_model_and_scaler(model, scaler, model_path='svm_model.pkl', scaler_path='scaler.pkl'):
    """保存模型和标准化器"""
    print("\n" + "="*60)
    print("保存模型...")
    print("="*60)
    
    # 保存模型
    joblib.dump(model, model_path)
    print(f"✓ SVM模型已保存到: {model_path}")
    
    # 保存标准化器
    joblib.dump(scaler, scaler_path)
    print(f"✓ 标准化器已保存到: {scaler_path}")
    
    # 同时保存为joblib格式（更高效）
    joblib.dump(model, 'svm_model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    print(f"✓ 模型和标准化器也已保存为.joblib格式")


def save_model_params_to_json(model, scaler, filename='svm_model_params.json'):
    """将模型参数保存为JSON格式"""
    print("\n保存模型参数到JSON...")
    
    params = {
        'model_type': 'SVM',
        'model_params': {
            'kernel': model.kernel,
            'C': model.C,
            'gamma': model.gamma,
            'probability': model.probability,
            'random_state': model.random_state,
            'cache_size': model.cache_size
        },
        'model_attributes': {
            'n_support_': model.n_support_.tolist(),
            'support_vectors_count': len(model.support_vectors_),
            'classes_': model.classes_.tolist(),
            'n_features_in_': model.n_features_in_,
            'shape_fit_': model.shape_fit_
        },
        'scaler_params': {
            'n_features_in_': scaler.n_features_in_,
            'with_mean': scaler.with_mean,
            'with_std': scaler.with_std
        }
    }
    
    with open(filename, 'w') as f:
        json.dump(params, f, indent=4)
    
    print(f"✓ 模型参数已保存到: {filename}")


def create_prediction_example(model, scaler, X, y):
    """创建预测示例代码 - 修复了y未定义的错误"""
    print("\n" + "="*60)
    print("创建预测示例...")
    print("="*60)
    
    prediction_code = '''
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
'''
    
    with open('prediction_example.py', 'w') as f:
        f.write(prediction_code)
    
    print("✓ 预测示例代码已保存到: prediction_example.py")
    
    # 测试预测
    X_scaled = scaler.transform(X[:1])
    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]
    
    print(f"\n预测测试（使用第一个训练样本）:")
    print(f"  真实标签: {y[0]}")
    print(f"  预测标签: {pred}")
    print(f"  预测是否正确: {'✓ 正确' if pred == y[0] else '✗ 错误'}")
    print(f"  预测概率: ")
    for cls, prob in zip(model.classes_, proba):
        print(f"    类别 {cls}: {prob:.4f}")


def main():
    """主函数"""
    print("="*60)
    print("SVM模型训练程序")
    print("="*60)
    
    # 1. 加载数据
    X, y = load_and_preprocess_data('train_data.csv')
    
    # 2. 训练SVM模型
    svm_model, scaler = train_svm_model(X, y)
    
    # 3. 评估模型
    metrics = evaluate_on_training_data(svm_model, scaler, X, y)
    
    # 4. 保存模型和标准化器
    save_model_and_scaler(svm_model, scaler)
    
    # 5. 保存模型参数到JSON
    save_model_params_to_json(svm_model, scaler)
    
    # 6. 创建预测示例 - 传入y参数
    create_prediction_example(svm_model, scaler, X, y)
    
    print("\n" + "="*60)
    print("训练完成！")
    print("="*60)
    print("\n生成的文件:")
    print("  1. svm_model.pkl - SVM模型（pickle格式）")
    print("  2. scaler.pkl - 标准化器（pickle格式）")
    print("  3. svm_model.joblib - SVM模型（joblib格式）")
    print("  4. scaler.joblib - 标准化器（joblib格式）")
    print("  5. svm_model_params.json - 模型参数（JSON格式）")
    print("  6. prediction_example.py - 预测示例代码")
    print("\n最终模型性能:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1-Score:  {metrics['f1_macro']:.4f} (macro)")
    print("\n使用模型进行预测:")
    print("  参考 prediction_example.py 文件中的示例代码")


if __name__ == "__main__":
    main()