#!/usr/bin/env python3
"""
模型比较程序：使用k折交叉验证比较随机森林、SVM和朴素贝叶斯模型
输出每个模型的accuracy, macro precision, macro recall, macro f1
按macro f1排名选出最优模型
【完全串行版本 - 低内存占用】
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess_data(file_path):
    """加载和预处理数据"""
    print("正在加载数据...")
    df = pd.read_csv(file_path)

    # 分离特征和标签
    X = df.iloc[:, :-1].values  # 所有列除了最后一列
    y = df.iloc[:, -1].values   # 最后一列是标签

    print(f"数据形状: {X.shape}")
    print(f"特征数量: {X.shape[1]}")
    print(f"样本数量: {X.shape[0]}")
    print(f"标签类别: {np.unique(y)}")
    print(f"类别分布: {pd.Series(y).value_counts().to_dict()}")

    return X, y


def create_models():
    """创建要比较的模型 - 全部串行版本"""
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=1  # 强制串行
        ),
        'SVM': SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            random_state=42,
            probability=True,
            cache_size=200  # 限制缓存大小(MB)
        ),
        'Naive Bayes': GaussianNB()
    }
    return models


def evaluate_models_serial(X, y, models, n_splits=5):
    """使用k折交叉验证评估模型 - 完全串行版本"""
    print(f"\n使用{n_splits}折交叉验证评估模型（完全串行模式）...")
    
    # 创建k折交叉验证
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # 预标准化数据（用于SVM），只做一次
    print("预标准化数据用于SVM...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    results = {}
    
    # 逐个模型评估
    for model_name, model in models.items():
        print(f"\n{'='*50}")
        print(f"评估 {model_name}...")
        print(f"{'='*50}")
        
        # 选择使用标准化还是原始数据
        if model_name == 'SVM':
            X_use = X_scaled
        else:
            X_use = X
        
        # 存储每折的分数
        fold_scores = {
            'accuracy': [],
            'precision_macro': [],
            'recall_macro': [],
            'f1_macro': []
        }
        
        # 逐折评估（串行）
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X_use, y), 1):
            print(f"  第 {fold_idx}/{n_splits} 折...", end=' ')
            
            # 划分数据
            X_train, X_test = X_use[train_idx], X_use[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测
            y_pred = model.predict(X_test)
            
            # 计算指标
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
            rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
            
            # 保存分数
            fold_scores['accuracy'].append(acc)
            fold_scores['precision_macro'].append(prec)
            fold_scores['recall_macro'].append(rec)
            fold_scores['f1_macro'].append(f1)
            
            print(f"F1: {f1:.4f}")
        
        # 计算平均指标和标准差
        model_results = {
            'accuracy': np.mean(fold_scores['accuracy']),
            'precision_macro': np.mean(fold_scores['precision_macro']),
            'recall_macro': np.mean(fold_scores['recall_macro']),
            'f1_macro': np.mean(fold_scores['f1_macro']),
            'accuracy_std': np.std(fold_scores['accuracy']),
            'precision_std': np.std(fold_scores['precision_macro']),
            'recall_std': np.std(fold_scores['recall_macro']),
            'f1_std': np.std(fold_scores['f1_macro'])
        }
        
        results[model_name] = model_results
        
        # 输出汇总结果
        print(f"\n{model_name} 汇总结果:")
        print(f"  Accuracy:        {model_results['accuracy']:.4f} (±{model_results['accuracy_std']:.4f})")
        print(f"  Macro Precision: {model_results['precision_macro']:.4f} (±{model_results['precision_std']:.4f})")
        print(f"  Macro Recall:    {model_results['recall_macro']:.4f} (±{model_results['recall_std']:.4f})")
        print(f"  Macro F1:        {model_results['f1_macro']:.4f} (±{model_results['f1_std']:.4f})")
    
    return results


def rank_models(results):
    """根据macro f1对模型进行排名"""
    print("\n" + "="*60)
    print("模型排名 (按Macro F1降序):")
    print("="*60)

    # 按macro f1排序
    sorted_models = sorted(results.items(), key=lambda x: x[1]['f1_macro'], reverse=True)

    rank_table = []
    for rank, (model_name, metrics) in enumerate(sorted_models, 1):
        rank_table.append({
            'Rank': rank,
            'Model': model_name,
            'Accuracy': f"{metrics['accuracy']:.4f} (±{metrics['accuracy_std']:.4f})",
            'Macro Precision': f"{metrics['precision_macro']:.4f} (±{metrics['precision_std']:.4f})",
            'Macro Recall': f"{metrics['recall_macro']:.4f} (±{metrics['recall_std']:.4f})",
            'Macro F1': f"{metrics['f1_macro']:.4f} (±{metrics['f1_std']:.4f})"
        })

    # 显示排名表
    df_rank = pd.DataFrame(rank_table)
    print(df_rank.to_string(index=False))

    # 显示最优模型
    best_model_name, best_metrics = sorted_models[0]
    print("\n" + "="*60)
    print(f"最优模型: {best_model_name}")
    print(f"Macro F1 Score: {best_metrics['f1_macro']:.4f}")
    print("="*60)

    return sorted_models


def save_results_to_csv(results, filename='model_comparison_results.csv'):
    """保存结果到CSV文件"""
    # 整理数据格式
    results_clean = {}
    for model_name, metrics in results.items():
        results_clean[model_name] = {
            'accuracy': metrics['accuracy'],
            'accuracy_std': metrics['accuracy_std'],
            'precision_macro': metrics['precision_macro'],
            'precision_std': metrics['precision_std'],
            'recall_macro': metrics['recall_macro'],
            'recall_std': metrics['recall_std'],
            'f1_macro': metrics['f1_macro'],
            'f1_std': metrics['f1_std']
        }
    
    results_df = pd.DataFrame(results_clean).T
    results_df.to_csv(filename)
    print(f"\n结果已保存到: {filename}")


def main():
    """主函数"""
    print("="*60)
    print("模型比较程序（完全串行版本）")
    print("比较: Random Forest, SVM, Naive Bayes")
    print("="*60)

    # 1. 加载数据
    X, y = load_and_preprocess_data('train_data.csv')

    # 2. 创建模型
    models = create_models()

    # 3. 评估模型（完全串行）
    results = evaluate_models_serial(X, y, models, n_splits=5)

    # 4. 排名模型
    sorted_models = rank_models(results)

    # 5. 保存结果
    save_results_to_csv(results)

    return sorted_models


if __name__ == "__main__":
    main()