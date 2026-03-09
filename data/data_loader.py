"""
数据加载器模块
支持PyTorch和TensorFlow/Keras的数据加载
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Callable, Union
from pathlib import Path

# 检查可用的深度学习框架
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

from utils import get_logger, get_config_value

logger = get_logger('data_loader')


class LUNA16Dataset:
    """
    LUNA16数据集类
    支持PyTorch和NumPy格式
    正确生成正负样本：
    - 正样本：从有结节的CT图像中，在结节位置附近裁剪patch
    - 负样本：从无结节的CT图像中随机裁剪patch
    """
    
    def __init__(
        self,
        data_dir: str,
        csv_file: str,
        patch_size: int = 64,
        transform: Optional[Callable] = None,
        mode: str = 'train',
        framework: str = 'pytorch',
        cache_images: bool = True,
        positive_sample_ratio: float = 0.5  # 正样本比例
    ):
        """
        初始化数据集
        
        Args:
            data_dir: 数据目录
            csv_file: CSV文件路径
            patch_size: Patch大小
            transform: 数据变换
            mode: 模式 ('train', 'val', 'test')
            framework: 框架 ('pytorch', 'tensorflow', 'numpy')
            cache_images: 是否缓存图像到内存
            positive_sample_ratio: 正样本比例（用于平衡数据集）
        """
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.transform = transform
        self.mode = mode
        self.framework = framework
        self.cache_images = cache_images
        self.positive_sample_ratio = positive_sample_ratio
        
        # 图像缓存
        self.image_cache = {}
        self.mask_cache = {}
         
        # 加载数据信息
        self.data_info = self._load_data_info(csv_file)
        
        # 分离正负样本
        self.positive_samples = self.data_info[self.data_info['label'] == 1].reset_index(drop=True)
        self.negative_samples = self.data_info[self.data_info['label'] == 0].reset_index(drop=True)
        
        logger.info(f"加载 {mode} 数据集: {len(self.data_info)} 个样本")
        logger.info(f"  - 正样本(有结节): {len(self.positive_samples)}")
        logger.info(f"  - 负样本(无结节): {len(self.negative_samples)}")
        
        # 预加载所有图像到内存（如果启用缓存）
        if self.cache_images:
            self._preload_images()
    
    def _preload_images(self):
        """预加载所有图像到内存"""
        logger.info("预加载图像到内存...")
        unique_series = self.data_info['seriesuid'].unique()
        for series_uid in unique_series:
            image_path = self.data_dir / 'images' / f'{series_uid}.npy'
            mask_path = self.data_dir / 'masks' / f'{series_uid}_mask.npy'
            
            if image_path.exists():
                try:
                    self.image_cache[series_uid] = np.load(image_path)
                    if mask_path.exists():
                        self.mask_cache[series_uid] = np.load(mask_path)
                except Exception as e:
                    logger.warning(f"无法加载图像 {series_uid}: {e}")
        logger.info(f"已缓存 {len(self.image_cache)} 个图像")
    
    def _load_data_info(self, csv_file: str) -> pd.DataFrame:
        """加载数据信息"""
        if not os.path.exists(csv_file):
            logger.warning(f"CSV文件不存在: {csv_file}，创建空数据集")
            return pd.DataFrame()
        
        df = pd.read_csv(csv_file)
        
        # 根据模式筛选数据
        if 'split' in df.columns:
            df = df[df['split'] == self.mode]
        
        return df.reset_index(drop=True)
    
    def __len__(self) -> int:
        return len(self.data_info)
    
    def _load_image(self, series_uid: str) -> np.ndarray:
        """加载图像（优先从缓存）"""
        if series_uid in self.image_cache:
            return self.image_cache[series_uid]
        
        image_path = self.data_dir / 'images' / f'{series_uid}.npy'
        if image_path.exists():
            return np.load(image_path)
        else:
            logger.warning(f"图像文件不存在: {image_path}")
            return np.random.randn(self.patch_size, self.patch_size, self.patch_size).astype(np.float32)
    
    def _load_mask(self, series_uid: str) -> np.ndarray:
        """加载掩码（优先从缓存）"""
        if series_uid in self.mask_cache:
            return self.mask_cache[series_uid]
        
        mask_path = self.data_dir / 'masks' / f'{series_uid}_mask.npy'
        if mask_path.exists():
            return np.load(mask_path)
        else:
            return np.ones((self.patch_size, self.patch_size, self.patch_size), dtype=np.float32)
    
    def _extract_positive_patch(self, row: pd.Series) -> np.ndarray:
        """
        从正样本中提取包含结节的patch
        在结节中心位置附近随机采样
        """
        series_uid = row['seriesuid']
        image = self._load_image(series_uid)
        depth, height, width = image.shape
        
        # 获取结节坐标（世界坐标转换为体素坐标）
        # 注意：CSV中的坐标是世界坐标，需要根据spacing转换
        # 这里简化处理，假设已经对齐
        center_z = int(row.get('coordZ', 0))
        center_y = int(row.get('coordY', 0))
        center_x = int(row.get('coordX', 0))
        diameter = row.get('diameter_mm', 10)
        
        # 在训练时添加随机偏移，增加数据多样性
        if self.mode == 'train':
            # 偏移范围与结节直径相关
            offset_range = max(5, int(diameter / 2))
            offset_z = np.random.randint(-offset_range, offset_range + 1)
            offset_y = np.random.randint(-offset_range, offset_range + 1)
            offset_x = np.random.randint(-offset_range, offset_range + 1)
        else:
            offset_z = offset_y = offset_x = 0
        
        z = max(0, min(center_z + offset_z, depth - self.patch_size))
        y = max(0, min(center_y + offset_y, height - self.patch_size))
        x = max(0, min(center_x + offset_x, width - self.patch_size))
        
        patch = image[z:z+self.patch_size, y:y+self.patch_size, x:x+self.patch_size]
        
        # 确保尺寸正确
        if patch.shape != (self.patch_size, self.patch_size, self.patch_size):
            result = np.zeros((self.patch_size, self.patch_size, self.patch_size), dtype=patch.dtype)
            d = min(patch.shape[0], self.patch_size)
            h = min(patch.shape[1], self.patch_size)
            w = min(patch.shape[2], self.patch_size)
            result[:d, :h, :w] = patch[:d, :h, :w]
            patch = result
        
        return patch.astype(np.float32)
    
    def _extract_negative_patch(self, row: pd.Series) -> np.ndarray:
        """
        从负样本中提取不包含结节的patch
        随机选择位置，但确保在肺部区域内
        """
        series_uid = row['seriesuid']
        image = self._load_image(series_uid)
        mask = self._load_mask(series_uid)
        depth, height, width = image.shape
        
        max_attempts = 50
        for _ in range(max_attempts):
            # 随机选择位置
            if depth > self.patch_size:
                z = np.random.randint(0, depth - self.patch_size + 1)
            else:
                z = 0
            
            if height > self.patch_size:
                y = np.random.randint(0, height - self.patch_size + 1)
            else:
                y = 0
            
            if width > self.patch_size:
                x = np.random.randint(0, width - self.patch_size + 1)
            else:
                x = 0
            
            patch = image[z:z+self.patch_size, y:y+self.patch_size, x:x+self.patch_size]
            patch_mask = mask[z:z+self.patch_size, y:y+self.patch_size, x:x+self.patch_size]
            
            # 确保patch在肺部区域内（至少有30%是肺组织）
            if np.sum(patch_mask) > (self.patch_size ** 3) * 0.3:
                # 确保尺寸正确
                if patch.shape != (self.patch_size, self.patch_size, self.patch_size):
                    result = np.zeros((self.patch_size, self.patch_size, self.patch_size), dtype=patch.dtype)
                    d = min(patch.shape[0], self.patch_size)
                    h = min(patch.shape[1], self.patch_size)
                    w = min(patch.shape[2], self.patch_size)
                    result[:d, :h, :w] = patch[:d, :h, :w]
                    patch = result
                return patch.astype(np.float32)
        
        # 如果找不到合适的patch，返回随机位置
        logger.warning(f"无法找到合适的负样本patch: {series_uid}")
        z = np.random.randint(0, max(1, depth - self.patch_size + 1))
        y = np.random.randint(0, max(1, height - self.patch_size + 1))
        x = np.random.randint(0, max(1, width - self.patch_size + 1))
        patch = image[z:z+self.patch_size, y:y+self.patch_size, x:x+self.patch_size]
        
        if patch.shape != (self.patch_size, self.patch_size, self.patch_size):
            result = np.zeros((self.patch_size, self.patch_size, self.patch_size), dtype=patch.dtype)
            d = min(patch.shape[0], self.patch_size)
            h = min(patch.shape[1], self.patch_size)
            w = min(patch.shape[2], self.patch_size)
            result[:d, :h, :w] = patch[:d, :h, :w]
            patch = result
        
        return patch.astype(np.float32)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        """
        获取单个样本
        
        Args:
            idx: 索引
            
        Returns:
            image: 图像数据 (patch_size, patch_size, patch_size)
            label: 标签 (0或1)
        """
        if len(self.data_info) == 0:
            # 返回虚拟数据
            image = np.random.randn(self.patch_size, self.patch_size, self.patch_size).astype(np.float32)
            label = np.random.randint(0, 2)
            return image, label
        
        row = self.data_info.iloc[idx]
        label = int(row.get('label', 0))
        
        # 根据标签提取对应的patch
        if label == 1:
            # 正样本：在结节位置附近提取patch
            image = self._extract_positive_patch(row)
        else:
            # 负样本：随机提取patch
            image = self._extract_negative_patch(row)
        
        # 数据归一化（如果还没归一化）
        if image.max() > 1.0 or image.min() < -1.0:
            # 假设CT值范围是-1000到400 HU
            image = np.clip(image, -1000, 400)
            image = (image + 1000) / 1400.0  # 归一化到0-1
        
        # 数据变换
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def to_pytorch_dataset(self):
        """转换为PyTorch数据集"""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch未安装")
        return PyTorchLUNA16Dataset(self)
    
    def to_tensorflow_dataset(self) -> 'tf.data.Dataset':
        """转换为TensorFlow数据集"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow未安装")
        
        def generator():
            for i in range(len(self)):
                image, label = self[i]
                # 添加通道维度 (D, H, W) -> (D, H, W, 1)
                image = np.expand_dims(image, axis=-1)
                yield image.astype(np.float32), np.int32(label)
        
        dataset = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(shape=(self.patch_size, self.patch_size, self.patch_size, 1), dtype=tf.float32),
                tf.TensorSpec(shape=(), dtype=tf.int32)
            )
        )
        
        return dataset


if PYTORCH_AVAILABLE:
    class PyTorchLUNA16Dataset(Dataset):
        """PyTorch LUNA16数据集包装器"""
        
        def __init__(self, base_dataset: LUNA16Dataset):
            self.base_dataset = base_dataset
        
        def __len__(self) -> int:
            return len(self.base_dataset)
        
        def __getitem__(self, idx: int):
            image, label = self.base_dataset[idx]
            
            # 转换为PyTorch格式 (D, H, W) -> (C, D, H, W)
            image = np.expand_dims(image, axis=0)
            
            return torch.FloatTensor(image), torch.FloatTensor([label])
else:
    PyTorchLUNA16Dataset = None


class DataAugmentation:
    """数据增强类"""
    
    def __init__(
        self,
        rotation_range: float = 10.0,
        flip_prob: float = 0.5,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        noise_std: float = 0.01
    ):
        """
        初始化数据增强
        
        Args:
            rotation_range: 旋转角度范围
            flip_prob: 翻转概率
            scale_range: 缩放范围
            noise_std: 噪声标准差
        """
        self.rotation_range = rotation_range
        self.flip_prob = flip_prob
        self.scale_range = scale_range
        self.noise_std = noise_std
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        应用数据增强
        
        Args:
            image: 输入图像
            
        Returns:
            augmented_image: 增强后的图像
        """
        from scipy import ndimage
        
        # 随机翻转
        if np.random.random() < self.flip_prob:
            axis = np.random.choice([0, 1, 2])
            image = np.flip(image, axis=axis)
        
        # 随机旋转
        if np.random.random() < 0.5:
            angle = np.random.uniform(-self.rotation_range, self.rotation_range)
            # 对每个切片进行旋转
            for i in range(image.shape[0]):
                image[i] = ndimage.rotate(image[i], angle, reshape=False, order=1)
        
        # 随机缩放
        if np.random.random() < 0.5:
            scale = np.random.uniform(*self.scale_range)
            zoomed = ndimage.zoom(image, scale, order=1)
            # 裁剪或填充到原始大小
            if zoomed.shape != image.shape:
                result = np.zeros_like(image)
                src_slices = []
                dst_slices = []
                for i in range(3):
                    src_start = max(0, (zoomed.shape[i] - image.shape[i]) // 2)
                    src_end = min(zoomed.shape[i], src_start + image.shape[i])
                    dst_start = max(0, (image.shape[i] - zoomed.shape[i]) // 2)
                    dst_end = dst_start + (src_end - src_start)
                    src_slices.append(slice(src_start, src_end))
                    dst_slices.append(slice(dst_start, dst_end))
                result[tuple(dst_slices)] = zoomed[tuple(src_slices)]
                image = result
        
        # 添加高斯噪声
        if np.random.random() < 0.5:
            noise = np.random.normal(0, self.noise_std, image.shape)
            image = image + noise
        
        return image.astype(np.float32)


def get_data_loaders(
    data_dir: str,
    csv_file: str,
    batch_size: int = 4,
    patch_size: int = 64,
    framework: str = 'pytorch',
    num_workers: int = 4,
    use_augmentation: bool = True
):
    """
    获取数据加载器
    
    Args:
        data_dir: 数据目录
        csv_file: CSV文件路径
        batch_size: 批次大小
        patch_size: Patch大小
        framework: 框架 ('pytorch', 'tensorflow')
        num_workers: 工作进程数
        use_augmentation: 是否使用数据增强
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
    """
    # 数据增强
    transform = None
    if use_augmentation:
        transform = DataAugmentation()
    
    if framework == 'pytorch':
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch未安装")
        
        # 创建数据集
        train_dataset = LUNA16Dataset(
            data_dir, csv_file, patch_size, transform, 'train', 'pytorch'
        )
        val_dataset = LUNA16Dataset(
            data_dir, csv_file, patch_size, None, 'val', 'pytorch'
        )
        test_dataset = LUNA16Dataset(
            data_dir, csv_file, patch_size, None, 'test', 'pytorch'
        )
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset.to_pytorch_dataset(),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset.to_pytorch_dataset(),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset.to_pytorch_dataset(),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        return train_loader, val_loader, test_loader
    
    elif framework == 'tensorflow':
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow未安装")
        
        # 创建数据集
        train_dataset = LUNA16Dataset(
            data_dir, csv_file, patch_size, transform, 'train', 'tensorflow'
        )
        val_dataset = LUNA16Dataset(
            data_dir, csv_file, patch_size, None, 'val', 'tensorflow'
        )
        test_dataset = LUNA16Dataset(
            data_dir, csv_file, patch_size, None, 'test', 'tensorflow'
        )
        
        # 转换为TensorFlow数据集
        train_loader = train_dataset.to_tensorflow_dataset().shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        val_loader = val_dataset.to_tensorflow_dataset().batch(batch_size).prefetch(tf.data.AUTOTUNE)
        test_loader = test_dataset.to_tensorflow_dataset().batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        return train_loader, val_loader, test_loader
    
    else:
        raise ValueError(f"不支持的框架: {framework}")


if __name__ == "__main__":
    # 测试数据加载器
    import logging
    logging.basicConfig(level=logging.INFO)
    
    data_dir = "./data/processed"
    csv_file = "./data/processed/dataset_info.csv"
    
    if os.path.exists(csv_file):
        dataset = LUNA16Dataset(data_dir, csv_file, mode='train', framework='numpy')
        print(f"数据集大小: {len(dataset)}")
        
        # 测试加载几个样本
        for i in range(min(5, len(dataset))):
            image, label = dataset[i]
            print(f"样本 {i}: 形状={image.shape}, 标签={label}, 值范围=[{image.min():.3f}, {image.max():.3f}]")
    else:
        print(f"CSV文件不存在: {csv_file}")
