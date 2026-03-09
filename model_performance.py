"""
模型性能评估可视化 - 专业的机器学习评估图表
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_curve, auc, precision_recall_curve, 
    average_precision_score, f1_score,
    accuracy_score, precision_score, recall_score,
    matthews_corrcoef, cohen_kappa_score
)
from sklearn.calibration import calibration_curve
import tensorflow as tf
from tensorflow import keras
from scipy.ndimage import zoom

# 设置样式
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9


def plot_confusion_matrix(y_true, y_pred, classes, normalize=False, title='Confusion Matrix'):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 使用seaborn热力图
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=classes, yticklabels=classes,
                square=True, linewidths=2, cbar_kws={"shrink": .8}, ax=ax)
    
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # 添加性能指标文本
    if not normalize:
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics_text = f'Sensitivity: {sensitivity:.3f}\nSpecificity: {specificity:.3f}\nAccuracy: {accuracy:.3f}'
        ax.text(1.25, 0.5, metrics_text, transform=ax.transAxes, 
                fontsize=11, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return fig


def plot_roc_curves(y_true, y_prob, title='ROC Curve'):
    """绘制ROC曲线"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # 绘制ROC曲线
    ax.plot(fpr, tpr, color='darkorange', lw=2.5, 
            label=f'ROC Curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
            label='Random Classifier (AUC = 0.500)')
    
    # 填充区域
    ax.fill_between(fpr, tpr, alpha=0.2, color='darkorange')
    
    # 设置坐标轴
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 添加AUC解释
    auc_text = f'AUC = {roc_auc:.3f}\n'
    if roc_auc >= 0.9:
        auc_text += 'Excellent'
    elif roc_auc >= 0.8:
        auc_text += 'Good'
    elif roc_auc >= 0.7:
        auc_text += 'Fair'
    elif roc_auc >= 0.6:
        auc_text += 'Poor'
    else:
        auc_text += 'Fail'
    
    ax.text(0.6, 0.2, auc_text, transform=ax.transAxes, 
            fontsize=11, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    return fig, roc_auc


def plot_precision_recall_curve(y_true, y_prob, title='Precision-Recall Curve'):
    """绘制精确率-召回率曲线"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 计算PR曲线
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    avg_precision = average_precision_score(y_true, y_prob)
    
    # 计算基线（随机分类器）
    baseline = np.sum(y_true) / len(y_true)
    
    # 绘制PR曲线
    ax.plot(recall, precision, color='blue', lw=2.5, 
            label=f'PR Curve (AP = {avg_precision:.3f})')
    ax.axhline(y=baseline, color='red', linestyle='--', lw=2, 
               label=f'Baseline (Random = {baseline:.3f})')
    
    # 填充区域
    ax.fill_between(recall, precision, alpha=0.2, color='blue')
    
    # 设置坐标轴
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall (Sensitivity)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    return fig, avg_precision


def plot_calibration_curve(y_true, y_prob, title='Calibration Curve'):
    """绘制校准曲线"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 计算校准曲线
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    
    # 绘制校准曲线
    ax.plot(prob_pred, prob_true, 's-', color='blue', lw=2, markersize=8, 
            label='Model Calibration')
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Perfectly Calibrated')
    
    # 设置坐标轴
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
    ax.set_ylabel('Fraction of Positives', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    return fig


def plot_threshold_analysis(y_true, y_prob):
    """绘制阈值分析图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 计算不同阈值的指标
    thresholds = np.arange(0.1, 1.0, 0.05)
    accuracies = []
    f1_scores = []
    precisions = []
    recalls = []
    
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        accuracies.append(accuracy_score(y_true, y_pred))
        f1_scores.append(f1_score(y_true, y_pred, zero_division=0))
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
    
    # 左图：F1, Precision, Recall vs Threshold
    ax1 = axes[0]
    ax1.plot(thresholds, f1_scores, 'b-', lw=2, marker='o', label='F1 Score')
    ax1.plot(thresholds, precisions, 'g-', lw=2, marker='s', label='Precision')
    ax1.plot(thresholds, recalls, 'r-', lw=2, marker='^', label='Recall')
    ax1.set_xlabel('Threshold', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax1.set_title('Metrics vs Threshold', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    
    # 标记最佳F1点
    best_f1_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_f1_idx]
    best_f1 = f1_scores[best_f1_idx]
    ax1.axvline(x=best_threshold, color='purple', linestyle='--', alpha=0.7)
    ax1.scatter([best_threshold], [best_f1], color='purple', s=100, zorder=5)
    ax1.text(best_threshold, best_f1 + 0.05, f'Best F1\n({best_threshold:.2f}, {best_f1:.3f})', 
             ha='center', fontsize=9, color='purple')
    
    # 右图：Accuracy vs Threshold
    ax2 = axes[1]
    ax2.plot(thresholds, accuracies, 'purple', lw=2, marker='d', label='Accuracy')
    ax2.set_xlabel('Threshold', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title('Accuracy vs Threshold', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    # 标记最佳Accuracy点
    best_acc_idx = np.argmax(accuracies)
    best_acc_threshold = thresholds[best_acc_idx]
    best_acc = accuracies[best_acc_idx]
    ax2.axvline(x=best_acc_threshold, color='orange', linestyle='--', alpha=0.7)
    ax2.scatter([best_acc_threshold], [best_acc], color='orange', s=100, zorder=5)
    ax2.text(best_acc_threshold, best_acc + 0.05, f'Best Acc\n({best_acc_threshold:.2f}, {best_acc:.3f})', 
             ha='center', fontsize=9, color='orange')
    
    plt.tight_layout()
    return fig, best_threshold


def plot_metrics_summary(metrics_dict):
    """绘制指标汇总图"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. 主要指标雷达图
    ax1 = axes[0, 0]
    categories = ['Accuracy', 'Precision', 'Recall', 'F1', 'Specificity']
    values = [
        metrics_dict['accuracy'],
        metrics_dict['precision'],
        metrics_dict['recall'],
        metrics_dict['f1_score'],
        metrics_dict['specificity']
    ]
    
    # 使用柱状图代替雷达图
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
    bars = ax1.bar(categories, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.set_ylim([0, 1])
    ax1.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax1.set_title('Key Performance Metrics', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{value:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 2. 指标对比表
    ax2 = axes[0, 1]
    ax2.axis('off')
    
    table_data = [
        ['Metric', 'Value', 'Interpretation'],
        ['Accuracy', f"{metrics_dict['accuracy']:.4f}", 'Overall correctness'],
        ['Precision', f"{metrics_dict['precision']:.4f}", 'Positive predictive value'],
        ['Recall', f"{metrics_dict['recall']:.4f}", 'Sensitivity / TPR'],
        ['Specificity', f"{metrics_dict['specificity']:.4f}", 'True negative rate'],
        ['F1 Score', f"{metrics_dict['f1_score']:.4f}", 'Harmonic mean of P&R'],
        ['AUC', f"{metrics_dict['auc']:.4f}" if metrics_dict['auc'] else 'N/A', 'Area under ROC curve'],
        ['MCC', f"{metrics_dict['mcc']:.4f}", 'Matthews correlation'],
        ['Kappa', f"{metrics_dict['kappa']:.4f}", 'Inter-rater agreement']
    ]
    
    table = ax2.table(cellText=table_data[1:], colLabels=table_data[0],
                     cellLoc='center', loc='center',
                     colWidths=[0.3, 0.25, 0.45])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # 设置表头样式
    for i in range(3):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax2.set_title('Detailed Metrics', fontsize=12, fontweight='bold')
    
    # 3. 混淆矩阵数值
    ax3 = axes[1, 0]
    cm = np.array(metrics_dict['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3, 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'],
                square=True, linewidths=2, cbar=False)
    ax3.set_ylabel('True Label', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
    ax3.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    
    # 4. 样本分布
    ax4 = axes[1, 1]
    labels = ['True Negatives', 'False Positives', 'False Negatives', 'True Positives']
    sizes = [cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]]
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#3498db']
    explode = (0, 0.05, 0.05, 0)
    
    wedges, texts, autotexts = ax4.pie(sizes, explode=explode, labels=labels, colors=colors,
                                       autopct='%1.1f%%', startangle=90,
                                       textprops={'fontsize': 9})
    ax4.set_title('Prediction Distribution', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    return fig


def evaluate_model_performance():
    """完整的模型性能评估"""
    
    print("=" * 70)
    print(" " * 20 + "MODEL PERFORMANCE EVALUATION")
    print("=" * 70)
    
    # 1. 加载模型
    print("\n[1/6] Loading model...")
    model_path = 'models/best_model.keras'
    if not os.path.exists(model_path):
        model_path = 'models/keras_model.keras'
    
    model = keras.models.load_model(model_path)
    print(f"    ✓ Model loaded: {model_path}")
    
    # 2. 准备数据
    print("\n[2/6] Preparing test data...")
    data_dir = Path('data/processed')
    csv_file = data_dir / 'dataset_info.csv'
    df = pd.read_csv(csv_file)
    print(f"    ✓ Loaded {len(df)} samples")
    
    # 3. 进行预测
    print("\n[3/6] Making predictions...")
    patch_size = 64
    X_list = []
    y_true = []
    
    for idx, row in df.iterrows():
        # 处理图像路径
        image_rel_path = row['image_path']
        if image_rel_path.startswith('./') or image_rel_path.startswith('.\\'):
            image_rel_path = image_rel_path[2:]
        if 'images' in image_rel_path:
            parts = image_rel_path.replace('\\', '/').split('/')
            if 'images' in parts:
                idx_img = parts.index('images')
                image_rel_path = '/'.join(parts[idx_img:])
        
        image_path = data_dir / image_rel_path
        
        if image_path.exists():
            full_image = np.load(image_path)
            depth, height, width = full_image.shape
            z = (depth - patch_size) // 2
            y = (height - patch_size) // 2
            x = (width - patch_size) // 2
            
            if depth >= patch_size and height >= patch_size and width >= patch_size:
                patch = full_image[z:z+patch_size, y:y+patch_size, x:x+patch_size]
            else:
                zoom_factors = [patch_size / s for s in full_image.shape]
                patch = zoom(full_image, zoom_factors, order=1)
            
            X_list.append(patch)
            # 标签：直径>3mm为结节
            label = 1 if row.get('diameter_mm', 0) > 3 else 0
            y_true.append(label)
    
    X = np.array(X_list)
    X = np.expand_dims(X, axis=-1)
    y_true = np.array(y_true)
    
    # 预测概率
    y_prob = model.predict(X, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    
    print(f"    ✓ Predictions completed")
    print(f"    ✓ Positive samples: {sum(y_true)}")
    print(f"    ✓ Negative samples: {len(y_true) - sum(y_true)}")
    
    # 4. 计算指标
    print("\n[4/6] Calculating metrics...")
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'mcc': matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0,
        'kappa': cohen_kappa_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0,
        'confusion_matrix': cm.tolist(),
        'total_samples': len(y_true),
        'positive_samples': int(sum(y_true)),
        'negative_samples': int(len(y_true) - sum(y_true))
    }
    
    # AUC
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        metrics['auc'] = auc(fpr, tpr)
        metrics['average_precision'] = average_precision_score(y_true, y_prob)
    else:
        metrics['auc'] = None
        metrics['average_precision'] = None
    
    print(f"    ✓ Metrics calculated")
    
    # 5. 生成可视化
    print("\n[5/6] Generating visualizations...")
    
    output_dir = Path('outputs')
    output_dir.mkdir(exist_ok=True)
    
    # 图1：混淆矩阵
    fig1 = plot_confusion_matrix(y_true, y_pred, classes=['Non-Nodule', 'Nodule'], 
                                 normalize=False, title='Confusion Matrix')
    fig1.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close(fig1)
    print("    ✓ Confusion matrix saved")
    
    # 图2：ROC曲线
    if metrics['auc'] is not None:
        fig2, _ = plot_roc_curves(y_true, y_prob, title='ROC Curve Analysis')
        fig2.savefig(output_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close(fig2)
        print("    ✓ ROC curve saved")
    
    # 图3：PR曲线
    if metrics['average_precision'] is not None:
        fig3, _ = plot_precision_recall_curve(y_true, y_prob, title='Precision-Recall Curve')
        fig3.savefig(output_dir / 'pr_curve.png', dpi=300, bbox_inches='tight')
        plt.close(fig3)
        print("    ✓ PR curve saved")
    
    # 图4：校准曲线
    fig4 = plot_calibration_curve(y_true, y_prob, title='Model Calibration')
    fig4.savefig(output_dir / 'calibration_curve.png', dpi=300, bbox_inches='tight')
    plt.close(fig4)
    print("    ✓ Calibration curve saved")
    
    # 图5：阈值分析
    fig5, best_threshold = plot_threshold_analysis(y_true, y_prob)
    fig5.savefig(output_dir / 'threshold_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(fig5)
    metrics['best_threshold'] = float(best_threshold)
    print("    ✓ Threshold analysis saved")
    
    # 图6：指标汇总
    fig6 = plot_metrics_summary(metrics)
    fig6.savefig(output_dir / 'metrics_summary.png', dpi=300, bbox_inches='tight')
    plt.close(fig6)
    print("    ✓ Metrics summary saved")
    
    # 6. 保存结果
    print("\n[6/6] Saving results...")
    import json
    with open(output_dir / 'performance_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print("    ✓ Metrics saved to JSON")
    
    # 打印结果
    print("\n" + "=" * 70)
    print(" " * 25 + "EVALUATION RESULTS")
    print("=" * 70)
    print(f"\nDataset:")
    print(f"  Total samples: {metrics['total_samples']}")
    print(f"  Positive (Nodules): {metrics['positive_samples']}")
    print(f"  Negative (Non-Nodules): {metrics['negative_samples']}")
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Positives:  {tp}")
    
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:      {metrics['accuracy']:.4f}")
    print(f"  Precision:     {metrics['precision']:.4f}")
    print(f"  Recall (TPR):  {metrics['recall']:.4f}")
    print(f"  Specificity:   {metrics['specificity']:.4f}")
    print(f"  F1 Score:      {metrics['f1_score']:.4f}")
    if metrics['auc'] is not None:
        print(f"  AUC-ROC:       {metrics['auc']:.4f}")
        print(f"  Avg Precision: {metrics['average_precision']:.4f}")
    print(f"  MCC:           {metrics['mcc']:.4f}")
    print(f"  Cohen's Kappa: {metrics['kappa']:.4f}")
    print(f"  Best Threshold:{metrics['best_threshold']:.2f}")
    
    print("\n" + "=" * 70)
    print("Generated Files:")
    print("  - outputs/confusion_matrix.png")
    print("  - outputs/roc_curve.png")
    print("  - outputs/pr_curve.png")
    print("  - outputs/calibration_curve.png")
    print("  - outputs/threshold_analysis.png")
    print("  - outputs/metrics_summary.png")
    print("  - outputs/performance_metrics.json")
    print("=" * 70)
    
    return metrics


if __name__ == '__main__':
    evaluate_model_performance()
