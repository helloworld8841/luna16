"""
模型基类模块
定义统一的模型接口
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import numpy as np

from utils import LoggerMixin, get_config_value


class BaseModel(ABC, LoggerMixin):
    """
    模型基类
    定义所有模型必须实现的接口
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, ...] = (64, 64, 64, 1),
        num_classes: int = 1,
        model_name: str = "base_model"
    ):
        """
        初始化模型
        
        Args:
            input_shape: 输入形状
            num_classes: 类别数
            model_name: 模型名称
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_name = model_name
        self.model = None
        self.is_compiled = False
        
        self.logger.info(f"初始化模型: {model_name}")
    
    @abstractmethod
    def build(self, **kwargs) -> Any:
        """
        构建模型
        
        Returns:
            model: 构建好的模型
        """
        pass
    
    @abstractmethod
    def compile(self, **kwargs):
        """编译模型"""
        pass
    
    @abstractmethod
    def train(
        self,
        train_data: Any,
        val_data: Any,
        epochs: int = 100,
        **kwargs
    ) -> Dict[str, Any]:
        """
        训练模型
        
        Args:
            train_data: 训练数据
            val_data: 验证数据
            epochs: 训练轮数
            
        Returns:
            history: 训练历史
        """
        pass
    
    @abstractmethod
    def evaluate(self, test_data: Any, **kwargs) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            test_data: 测试数据
            
        Returns:
            metrics: 评估指标
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """
        预测
        
        Args:
            X: 输入数据
            
        Returns:
            predictions: 预测结果
        """
        pass
    
    @abstractmethod
    def save(self, filepath: str):
        """
        保存模型
        
        Args:
            filepath: 保存路径
        """
        pass
    
    @abstractmethod
    def load(self, filepath: str):
        """
        加载模型
        
        Args:
            filepath: 模型路径
        """
        pass
    
    def get_model_summary(self) -> str:
        """
        获取模型摘要
        
        Returns:
            summary: 模型摘要字符串
        """
        if self.model is None:
            return "模型未构建"
        
        try:
            # PyTorch模型
            from torchsummary import summary
            return str(summary(self.model, self.input_shape))
        except:
            try:
                # TensorFlow/Keras模型
                return self.model.summary()
            except:
                return "无法获取模型摘要"
    
    def count_parameters(self) -> int:
        """
        计算模型参数数量
        
        Returns:
            count: 参数数量
        """
        if self.model is None:
            return 0
        
        try:
            # PyTorch模型
            return sum(p.numel() for p in self.model.parameters())
        except:
            try:
                # TensorFlow/Keras模型
                return self.model.count_params()
            except:
                return 0
    
    def get_config(self) -> Dict[str, Any]:
        """
        获取模型配置
        
        Returns:
            config: 配置字典
        """
        return {
            'model_name': self.model_name,
            'input_shape': self.input_shape,
            'num_classes': self.num_classes,
            'num_parameters': self.count_parameters()
        }
