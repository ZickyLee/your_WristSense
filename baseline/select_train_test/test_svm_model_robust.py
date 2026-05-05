#!/usr/bin/env python3
"""
SVM模型测试程序
在测试集上评估训练好的SVM模型
计算Accuracy, Precision, Recall, F1-score和混淆矩阵
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体（用于混淆矩阵显示）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def load_test_data(file_path):
    """加载测试数据"""
    print("="*60)
    print("加载测试数据...")
    print("="*60)

    df = pd.read_csv(file_path)

    print("原始列名：", df.columns.tolist())
    print("原始数据类型：")
    print(df.dtypes)

    # 第一列为标签
    y_test = df.iloc[:, 0]
    X_test = df.iloc[:, 1:]

    # 找出非数值列
    non_numeric_cols = X_test.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_cols:
        print("检测到非数值特征列，将删除：", non_numeric_cols)
        for col in non_numeric_cols:
            print(f"{col} 示例值: {X_test[col].head(5).tolist()}")

    # 只保留数值列
    X_test = X_test.select_dtypes(include=[np.number])

    print("最终特征列：", X_test.columns.tolist())
    print(f"测试数据形状: {X_test.shape}")
    print(f"标签类别: {np.unique(y_test)}")

    return X_test.values, y_test.values


def load_model_and_scaler(model_path='svm_model.pkl', scaler_path='scaler.pkl'):
    """加载训练好的模型和标准化器"""
    print("\n" + "="*60)
    print("加载模型...")
    print("="*60)
    
    # 尝试加载不同格式的模型文件
    try:
        model = joblib.load(model_path)
        print(f"✓ 模型加载成功: {model_path}")
    except:
        try:
            model = joblib.load('svm_model.joblib')
            print(f"✓ 模型加载成功: svm_model.joblib")
        except:
            raise FileNotFoundError("找不到模型文件！请确保 svm_model.pkl 或 svm_model.joblib 存在")
    
    try:
        scaler = joblib.load(scaler_path)
        print(f"✓ 标准化器加载成功: {scaler_path}")
    except:
        try:
            scaler = joblib.load('scaler.joblib')
            print(f"✓ 标准化器加载成功: scaler.joblib")
        except:
            raise FileNotFoundError("找不到标准化器文件！请确保 scaler.pkl 或 scaler.joblib 存在")
    
    return model, scaler


def evaluate_model(model, scaler, X_test, y_test):
    """评估模型性能"""
    print("\n" + "="*60)
    print("评估模型性能...")
    print("="*60)
    
    # 1. 标准化测试数据
    print("\n1. 标准化测试数据...")
    X_test_scaled = scaler.transform(X_test)
    print("   ✓ 标准化完成")
    
    # 2. 预测
    print("\n2. 进行预测...")
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    print("   ✓ 预测完成")
    
    # 3. 计算各种指标
    print("\n3. 计算评估指标...")
    
    # 基础指标
    accuracy = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average='macro')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    precision_weighted = precision_score(y_test, y_pred, average='weighted')
    recall_weighted = recall_score(y_test, y_pred, average='weighted')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    # 每个类别的指标
    precision_per_class = precision_score(y_test, y_pred, average=None)
    recall_per_class = recall_score(y_test, y_pred, average=None)
    f1_per_class = f1_score(y_test, y_pred, average=None)
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    
    results = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'classes': model.classes_
    }
    
    return results


def print_results(results):
    """打印评估结果"""
    print("\n" + "="*60)
    print("测试结果")
    print("="*60)
    
    # 总体指标
    print("\n【总体性能指标】")
    print("-" * 40)
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"\nMacro Average:")
    print(f"  Precision: {results['precision_macro']:.4f}")
    print(f"  Recall:    {results['recall_macro']:.4f}")
    print(f"  F1-Score:  {results['f1_macro']:.4f}")
    print(f"\nWeighted Average:")
    print(f"  Precision: {results['precision_weighted']:.4f}")
    print(f"  Recall:    {results['recall_weighted']:.4f}")
    print(f"  F1-Score:  {results['f1_weighted']:.4f}")
    
    # 每个类别的指标
    print("\n【每个类别的性能指标】")
    print("-" * 60)
    print(f"{'类别':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'支持样本数':<10}")
    print("-" * 60)
    
    # 计算每个类别的样本数
    unique, counts = np.unique(results['y_test'], return_counts=True)
    class_counts = dict(zip(unique, counts))
    
    for i, cls in enumerate(results['classes']):
        count = class_counts.get(cls, 0)
        print(f"{cls:<10} {results['precision_per_class'][i]:<12.4f} "
              f"{results['recall_per_class'][i]:<12.4f} "
              f"{results['f1_per_class'][i]:<12.4f} {count:<10}")
    
    # 详细分类报告
    print("\n【详细分类报告】")
    print("-" * 60)
    print(classification_report(results['y_test'], results['y_pred'], 
                               target_names=[str(c) for c in results['classes']]))


def plot_confusion_matrix(results, save_path='confusion_matrix.png'):
    """绘制并保存混淆矩阵"""
    print("\n" + "="*60)
    print("生成混淆矩阵图...")
    print("="*60)
    
    cm = results['confusion_matrix']
    classes = [str(c) for c in results['classes']]
    
    # 创建图形
    plt.figure(figsize=(10, 8))
    
    # 绘制热力图
    sns.heatmap(cm, 
                annot=True,           # 显示数值
                fmt='d',              # 整数格式
                cmap='Blues',         # 颜色方案
                xticklabels=classes,
                yticklabels=classes,
                square=True,          # 正方形格子
                cbar_kws={'label': '样本数量'})
    
    plt.title('混淆矩阵 (Confusion Matrix)', fontsize=16, pad=20)
    plt.xlabel('预测标签 (Predicted Label)', fontsize=12)
    plt.ylabel('真实标签 (True Label)', fontsize=12)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ 混淆矩阵已保存到: {save_path}")
    
    # 显示图片
    plt.show()
    
    # 同时保存一个带归一化的混淆矩阵
    plt.figure(figsize=(10, 8))
    
    # 计算归一化的混淆矩阵
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, 
                annot=True, 
                fmt='.2%',            # 百分比格式
                cmap='Blues',
                xticklabels=classes,
                yticklabels=classes,
                square=True,
                cbar_kws={'label': '比例'})
    
    plt.title('归一化混淆矩阵 (Normalized Confusion Matrix)', fontsize=16, pad=20)
    plt.xlabel('预测标签 (Predicted Label)', fontsize=12)
    plt.ylabel('真实标签 (True Label)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
    print(f"✓ 归一化混淆矩阵已保存到: confusion_matrix_normalized.png")
    plt.show()


def save_results_to_csv(results, filename='test_results.csv'):
    """保存测试结果到CSV文件"""
    print("\n" + "="*60)
    print("保存测试结果...")
    print("="*60)
    
    # 创建结果DataFrame
    results_dict = {
        'Metric': ['Accuracy', 
                   'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)',
                   'Precision (Weighted)', 'Recall (Weighted)', 'F1-Score (Weighted)'],
        'Value': [
            results['accuracy'],
            results['precision_macro'],
            results['recall_macro'],
            results['f1_macro'],
            results['precision_weighted'],
            results['recall_weighted'],
            results['f1_weighted']
        ]
    }
    
    df_results = pd.DataFrame(results_dict)
    df_results.to_csv(filename, index=False)
    print(f"✓ 测试结果已保存到: {filename}")
    
    # 保存每个类别的详细结果
    per_class_dict = {
        'Class': results['classes'],
        'Precision': results['precision_per_class'],
        'Recall': results['recall_per_class'],
        'F1-Score': results['f1_per_class']
    }
    
    df_per_class = pd.DataFrame(per_class_dict)
    df_per_class.to_csv('test_results_per_class.csv', index=False)
    print(f"✓ 每个类别的结果已保存到: test_results_per_class.csv")
    
    # 保存混淆矩阵
    cm_df = pd.DataFrame(
        results['confusion_matrix'],
        index=[f'True_{c}' for c in results['classes']],
        columns=[f'Pred_{c}' for c in results['classes']]
    )
    cm_df.to_csv('confusion_matrix.csv')
    print(f"✓ 混淆矩阵已保存到: confusion_matrix.csv")


def save_predictions(results, filename='test_predictions.csv'):
    """保存预测结果"""
    print("\n保存预测结果...")
    
    # 创建预测结果DataFrame
    predictions_df = pd.DataFrame({
        'True_Label': results['y_test'],
        'Predicted_Label': results['y_pred'],
    })
    
    # 添加预测概率
    for i, cls in enumerate(results['classes']):
        predictions_df[f'Prob_Class_{cls}'] = results['y_pred_proba'][:, i]
    
    # 添加预测是否正确
    predictions_df['Correct'] = predictions_df['True_Label'] == predictions_df['Predicted_Label']
    
    predictions_df.to_csv(filename, index=False)
    print(f"✓ 预测详情已保存到: {filename}")


def main():
    """主函数"""
    print("="*60)
    print("SVM模型测试程序")
    print("="*60)
    
    # 1. 加载测试数据
    X_test, y_test = load_test_data('robust_data.csv')
    
    # 2. 加载模型和标准化器
    model, scaler = load_model_and_scaler()
    
    # 3. 评估模型
    results = evaluate_model(model, scaler, X_test, y_test)
    
    # 4. 打印结果
    print_results(results)
    
    # 5. 绘制混淆矩阵
    plot_confusion_matrix(results)
    
    # 6. 保存结果
    save_results_to_csv(results)
    
    # 7. 保存预测详情
    save_predictions(results)
    
    print("\n" + "="*60)
    print("测试完成！")
    print("="*60)
    print("\n生成的文件:")
    print("  1. confusion_matrix.png - 混淆矩阵图")
    print("  2. confusion_matrix_normalized.png - 归一化混淆矩阵图")
    print("  3. confusion_matrix.csv - 混淆矩阵数据")
    print("  4. test_results.csv - 总体测试结果")
    print("  5. test_results_per_class.csv - 每个类别的详细结果")
    print("  6. test_predictions.csv - 每个样本的预测详情")
    
    # 打印最终总结
    print("\n【最终测试总结】")
    print("-" * 40)
    print(f"测试样本总数: {len(y_test)}")
    print(f"正确预测数: {(results['y_test'] == results['y_pred']).sum()}")
    print(f"错误预测数: {(results['y_test'] != results['y_pred']).sum()}")
    print(f"准确率: {results['accuracy']:.2%}")
    print(f"Macro F1-Score: {results['f1_macro']:.4f}")


if __name__ == "__main__":
    main()