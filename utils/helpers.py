"""
辅助工具函数模块
"""

import os
import json
import yaml
import random
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timedelta


def set_random_seed(seed: int = 42):
    """
    设置随机种子，保证实验可复现
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    os.environ['PYTHONHASHSEED'] = str(seed)


def create_directories(paths: List[str]):
    """
    批量创建目录
    
    Args:
        paths: 目录路径列表
    """
    for path in paths:
        os.makedirs(path, exist_ok=True)


def save_json(data: Dict[str, Any], filepath: str, indent: int = 4):
    """
    保存JSON文件
    
    Args:
        data: 数据字典
        filepath: 文件路径
        indent: 缩进空格数
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(filepath: str) -> Dict[str, Any]:
    """
    加载JSON文件
    
    Args:
        filepath: 文件路径
        
    Returns:
        data: 数据字典
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_yaml(data: Dict[str, Any], filepath: str):
    """
    保存YAML文件
    
    Args:
        data: 数据字典
        filepath: 文件路径
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)


def load_yaml(filepath: str) -> Dict[str, Any]:
    """
    加载YAML文件
    
    Args:
        filepath: 文件路径
        
    Returns:
        data: 数据字典
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_device(use_gpu: bool = True, gpu_id: int = 0) -> str:
    """
    获取计算设备
    
    Args:
        use_gpu: 是否使用GPU
        gpu_id: GPU设备ID
        
    Returns:
        device: 设备名称
    """
    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                return f'cuda:{gpu_id}'
        except ImportError:
            pass
        
        try:
            import tensorflow as tf
            if tf.config.list_physical_devices('GPU'):
                return f'/GPU:{gpu_id}'
        except ImportError:
            pass
    
    return 'cpu'


def format_time(seconds: float) -> str:
    """
    格式化时间
    
    Args:
        seconds: 秒数
        
    Returns:
        time_str: 格式化后的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def get_current_time(format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    获取当前时间字符串
    
    Args:
        format_str: 时间格式
        
    Returns:
        time_str: 时间字符串
    """
    return datetime.now().strftime(format_str)


def count_parameters(model) -> int:
    """
    计算模型参数数量
    
    Args:
        model: 模型对象
        
    Returns:
        count: 参数数量
    """
    try:
        # PyTorch模型
        return sum(p.numel() for p in model.parameters())
    except:
        try:
            # TensorFlow/Keras模型
            return model.count_params()
        except:
            return 0


def get_model_size(model) -> str:
    """
    获取模型大小
    
    Args:
        model: 模型对象
        
    Returns:
        size_str: 模型大小字符串
    """
    param_size = count_parameters(model)
    
    if param_size < 1e6:
        return f"{param_size:,} ({param_size / 1e3:.2f}K)"
    else:
        return f"{param_size:,} ({param_size / 1e6:.2f}M)"


class AverageMeter:
    """计算和存储平均值和当前值"""
    
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()
    
    def reset(self):
        """重置计数器"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """
        更新计数器
        
        Args:
            val: 当前值
            n: 样本数
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


class ProgressTracker:
    """进度跟踪器"""
    
    def __init__(self, total: int, desc: str = ""):
        """
        初始化进度跟踪器
        
        Args:
            total: 总数
            desc: 描述
        """
        self.total = total
        self.desc = desc
        self.current = 0
        self.start_time = datetime.now()
    
    def update(self, n: int = 1):
        """
        更新进度
        
        Args:
            n: 增量
        """
        self.current += n
    
    def get_progress(self) -> float:
        """
        获取进度百分比
        
        Returns:
            progress: 进度百分比
        """
        return 100.0 * self.current / self.total if self.total > 0 else 0
    
    def get_eta(self) -> str:
        """
        获取预计剩余时间
        
        Returns:
            eta: 预计剩余时间字符串
        """
        if self.current == 0:
            return "N/A"
        
        elapsed = (datetime.now() - self.start_time).total_seconds()
        eta = elapsed * (self.total - self.current) / self.current
        
        return format_time(eta)
    
    def __str__(self):
        progress = self.get_progress()
        eta = self.get_eta()
        return f"{self.desc}: {self.current}/{self.total} ({progress:.1f}%) ETA: {eta}"


def ensure_dir(path: str):
    """
    确保目录存在
    
    Args:
        path: 目录路径
    """
    os.makedirs(path, exist_ok=True)


def split_dataset(
    dataset_size: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[int], List[int], List[int]]:
    """
    划分数据集
    
    Args:
        dataset_size: 数据集大小
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
        
    Returns:
        train_indices: 训练集索引
        val_indices: 验证集索引
        test_indices: 测试集索引
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须等于1"
    
    np.random.seed(seed)
    indices = np.random.permutation(dataset_size)
    
    train_size = int(dataset_size * train_ratio)
    val_size = int(dataset_size * val_ratio)
    
    train_indices = indices[:train_size].tolist()
    val_indices = indices[train_size:train_size + val_size].tolist()
    test_indices = indices[train_size + val_size:].tolist()
    
    return train_indices, val_indices, test_indices


def memory_usage() -> str:
    """
    获取当前内存使用情况
    
    Returns:
        memory_str: 内存使用字符串
    """
    try:
        import psutil
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        mem_mb = mem_info.rss / 1024 / 1024
        return f"{mem_mb:.1f} MB"
    except ImportError:
        return "N/A"


def print_config(config: Dict[str, Any], indent: int = 0):
    """
    打印配置
    
    Args:
        config: 配置字典
        indent: 缩进级别
    """
    for key, value in config.items():
        if isinstance(value, dict):
            print("  " * indent + f"{key}:")
            print_config(value, indent + 1)
        else:
            print("  " * indent + f"{key}: {value}")
