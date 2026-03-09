"""
评估指标计算模块
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
)
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    metrics_list: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率
        metrics_list: 要计算的指标列表
        
    Returns:
        metrics: 指标字典
    """
    if metrics_list is None:
        metrics_list = ['accuracy', 'precision', 'recall', 'f1_score', 'specificity', 'sensitivity']
    
    metrics = {}
    
    # 基本指标
    if 'accuracy' in metrics_list:
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    if 'precision' in metrics_list:
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    
    if 'recall' in metrics_list or 'sensitivity' in metrics_list:
        recall = recall_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall
        metrics['sensitivity'] = recall
    
    if 'f1_score' in metrics_list:
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
    
    # 混淆矩阵相关指标
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    if 'specificity' in metrics_list:
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['specificity'] = specificity
    
    if 'npv' in metrics_list:  # Negative Predictive Value
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        metrics['npv'] = npv
    
    if 'ppv' in metrics_list:  # Positive Predictive Value
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['ppv'] = ppv
    
    # AUC
    if y_prob is not None and 'auc' in metrics_list:
        try:
            metrics['auc'] = roc_auc_score(y_true, y_prob)
        except:
            metrics['auc'] = 0.5
    
    # Average Precision
    if y_prob is not None and 'ap' in metrics_list:
        try:
            metrics['ap'] = average_precision_score(y_true, y_prob)
        except:
            metrics['ap'] = 0
    
    return metrics


class MetricsCalculator:
    """指标计算器类"""
    
    def __init__(self, metrics_list: Optional[List[str]] = None):
        """
        初始化指标计算器
        
        Args:
            metrics_list: 要计算的指标列表
        """
        self.metrics_list = metrics_list or ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        self.reset()
    
    def reset(self):
        """重置计算器"""
        self.y_true_list = []
        self.y_pred_list = []
        self.y_prob_list = []
        self.metrics_history = []
    
    def update(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None):
        """
        更新指标
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_prob: 预测概率
        """
        self.y_true_list.extend(y_true.flatten())
        self.y_pred_list.extend(y_pred.flatten())
        
        if y_prob is not None:
            self.y_prob_list.extend(y_prob.flatten())
    
    def compute(self) -> Dict[str, float]:
        """
        计算指标
        
        Returns:
            metrics: 指标字典
        """
        y_true = np.array(self.y_true_list)
        y_pred = np.array(self.y_pred_list)
        y_prob = np.array(self.y_prob_list) if self.y_prob_list else None
        
        metrics = calculate_metrics(y_true, y_pred, y_prob, self.metrics_list)
        self.metrics_history.append(metrics)
        
        return metrics
    
    def get_best_metrics(self, metric_name: str = 'auc') -> Tuple[Dict[str, float], int]:
        """
        获取最佳指标
        
        Args:
            metric_name: 用于比较的指标名称
            
        Returns:
            best_metrics: 最佳指标
            best_epoch: 最佳轮次
        """
        if not self.metrics_history:
            return {}, -1
        
        best_epoch = 0
        best_value = self.metrics_history[0].get(metric_name, 0)
        
        for i, metrics in enumerate(self.metrics_history):
            value = metrics.get(metric_name, 0)
            if value > best_value:
                best_value = value
                best_epoch = i
        
        return self.metrics_history[best_epoch], best_epoch
    
    def get_metrics_history(self) -> List[Dict[str, float]]:
        """
        获取指标历史
        
        Returns:
            metrics_history: 指标历史列表
        """
        return self.metrics_history
    
    def print_metrics(self, metrics: Optional[Dict[str, float]] = None):
        """
        打印指标
        
        Args:
            metrics: 指标字典，如果为None则计算当前指标
        """
        if metrics is None:
            metrics = self.compute()
        
        print("\n" + "=" * 50)
        print("评估指标:")
        print("=" * 50)
        for name, value in metrics.items():
            print(f"{name:20s}: {value:.4f}")
        print("=" * 50)


def calculate_dice_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    计算Dice系数（用于分割任务）
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        
    Returns:
        dice: Dice系数
    """
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred)
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return 2.0 * intersection / union


def calculate_iou(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    计算IoU（Intersection over Union）
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        
    Returns:
        iou: IoU值
    """
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return intersection / union


def calculate_hd95(y_true: np.ndarray, y_pred: np.ndarray, spacing: Optional[Tuple] = None) -> float:
    """
    计算95% Hausdorff距离（用于分割任务）
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        spacing: 体素间距
        
    Returns:
        hd95: 95% Hausdorff距离
    """
    from scipy.ndimage import distance_transform_edt
    
    if spacing is None:
        spacing = (1.0, 1.0, 1.0)
    
    # 计算距离变换
    y_true_dt = distance_transform_edt(~y_true, sampling=spacing)
    y_pred_dt = distance_transform_edt(~y_pred, sampling=spacing)
    
    # 计算边界点
    y_true_border = y_true_dt == 0
    y_pred_border = y_pred_dt == 0
    
    if not np.any(y_true_border) or not np.any(y_pred_border):
        return 0.0
    
    # 计算距离
    dist_y_true = y_pred_dt[y_true_border]
    dist_y_pred = y_true_dt[y_pred_border]
    
    # 计算95% Hausdorff距离
    hd95 = max(
        np.percentile(dist_y_true, 95),
        np.percentile(dist_y_pred, 95)
    )
    
    return hd95
