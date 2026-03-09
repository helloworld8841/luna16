"""
LUNA16数据集数据预处理模块
包含数据加载、归一化、肺部分割、数据增强等功能
"""

import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from skimage import morphology, measure
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class LUNA16Preprocessor:
    """
    LUNA16数据集预处理器
    """
    
    def __init__(self, data_path, output_path, annotation_file=None):
        """
        初始化预处理器
        
        Args:
            data_path: 原始数据路径
            output_path: 输出路径
            annotation_file: 标注文件路径
        """
        self.data_path = data_path
        self.output_path = output_path
        self.annotation_file = annotation_file
        
        # 创建输出目录
        os.makedirs(output_path, exist_ok=True)
        os.makedirs(os.path.join(output_path, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'masks'), exist_ok=True)
        
        # 加载标注数据
        if annotation_file and os.path.exists(annotation_file):
            self.annotations = pd.read_csv(annotation_file)
        else:
            self.annotations = None
    
    def load_mhd_file(self, file_path):
        """
        加载.mhd格式的CT图像文件
        
        Args:
            file_path: MHD文件路径
            
        Returns:
            image_array: 3D numpy数组
            origin: 原点坐标
            spacing: 体素间距
        """
        itk_image = sitk.ReadImage(file_path)
        image_array = sitk.GetArrayFromImage(itk_image)
        origin = np.array(list(reversed(itk_image.GetOrigin())))
        spacing = np.array(list(reversed(itk_image.GetSpacing())))
        
        return image_array, origin, spacing
    
    def normalize_ct_image(self, image, min_bound=-1000, max_bound=400):
        """
        对CT图像进行归一化处理
        将HU值归一化到0-1范围
        
        Args:
            image: 原始CT图像数组
            min_bound: HU值下限
            max_bound: HU值上限
            
        Returns:
            normalized_image: 归一化后的图像
        """
        image = np.clip(image, min_bound, max_bound)
        normalized_image = (image - min_bound) / (max_bound - min_bound)
        return normalized_image
    
    def resample_image(self, image, spacing, new_spacing=[1, 1, 1]):
        """
        对图像进行重采样，统一体素间距
        
        Args:
            image: 3D图像数组
            spacing: 当前体素间距
            new_spacing: 目标体素间距
            
        Returns:
            resampled_image: 重采样后的图像
            new_spacing: 新的体素间距
        """
        resize_factor = spacing / new_spacing
        new_real_shape = image.shape * resize_factor
        new_shape = np.round(new_real_shape)
        real_resize_factor = new_shape / image.shape
        new_spacing = spacing / real_resize_factor
        
        resampled_image = ndimage.zoom(image, real_resize_factor, order=1)
        
        return resampled_image, new_spacing
    
    def segment_lung_mask(self, image, fill_lung_structures=True):
        """
        使用形态学操作分割肺部区域
        
        Args:
            image: 3D CT图像
            fill_lung_structures: 是否填充肺部结构
            
        Returns:
            lung_mask: 肺部掩码
        """
        # 转换为二值图像
        binary_image = np.array(image > -320, dtype=np.int8) + 1
        
        # 标记连通区域
        labels = measure.label(binary_image)
        
        # 获取背景标签
        background_label = labels[0, 0, 0]
        
        # 将背景设为0
        binary_image[background_label == labels] = 2
        
        # 形态学操作
        for i in range(binary_image.shape[0]):
            current_slice = binary_image[i]
            
            # 腐蚀操作
            current_slice = ndimage.binary_erosion(
                current_slice, 
                iterations=1
            )
            
            # 膨胀操作
            current_slice = ndimage.binary_dilation(
                current_slice, 
                iterations=1
            )
            
            binary_image[i] = current_slice
        
        # 生成肺部掩码
        lung_mask = np.array(binary_image == 1, dtype=np.int8)
        
        if fill_lung_structures:
            # 填充肺部内部结构
            for i in range(lung_mask.shape[0]):
                current_slice = lung_mask[i]
                current_slice = ndimage.binary_fill_holes(current_slice)
                lung_mask[i] = current_slice
        
        return lung_mask
    
    def extract_patches(self, image, mask, patch_size=64, stride=32):
        """
        从图像中提取patches
        
        Args:
            image: 3D图像
            mask: 肺部掩码
            patch_size: patch大小
            stride: 步长
            
        Returns:
            patches: 提取的patches列表
            positions: patch位置列表
        """
        patches = []
        positions = []
        
        depth, height, width = image.shape
        
        for z in range(0, depth - patch_size + 1, stride):
            for y in range(0, height - patch_size + 1, stride):
                for x in range(0, width - patch_size + 1, stride):
                    # 检查patch是否在肺部区域内
                    patch_mask = mask[z:z+patch_size, y:y+patch_size, x:x+patch_size]
                    
                    # 如果patch中有足够的肺部区域，则保留
                    if np.sum(patch_mask) > (patch_size ** 3) * 0.1:
                        patch = image[z:z+patch_size, y:y+patch_size, x:x+patch_size]
                        patches.append(patch)
                        positions.append((z, y, x))
        
        return patches, positions
    
    def augment_data(self, image, rotation_range=10, flip=True):
        """
        数据增强
        
        Args:
            image: 输入图像
            rotation_range: 旋转角度范围
            flip: 是否进行翻转
            
        Returns:
            augmented_images: 增强后的图像列表
        """
        augmented_images = [image]
        
        # 随机旋转
        if rotation_range > 0:
            angle = np.random.uniform(-rotation_range, rotation_range)
            rotated = ndimage.rotate(image, angle, axes=(1, 2), reshape=False)
            augmented_images.append(rotated)
        
        # 翻转
        if flip:
            # 水平翻转
            flipped_h = np.flip(image, axis=2)
            augmented_images.append(flipped_h)
            
            # 垂直翻转
            flipped_v = np.flip(image, axis=1)
            augmented_images.append(flipped_v)
        
        return augmented_images
    
    def process_single_scan(self, file_path, save_name=None):
        """
        处理单个CT扫描
        
        Args:
            file_path: CT文件路径
            save_name: 保存名称
            
        Returns:
            processed_data: 处理后的数据字典
        """
        if save_name is None:
            save_name = os.path.basename(file_path).replace('.mhd', '')
        
        print(f"Processing {save_name}...")
        
        # 加载图像
        image, origin, spacing = self.load_mhd_file(file_path)
        
        # 归一化
        normalized_image = self.normalize_ct_image(image)
        
        # 重采样
        resampled_image, new_spacing = self.resample_image(normalized_image, spacing)
        
        # 肺部分割
        lung_mask = self.segment_lung_mask(image)
        resampled_mask, _ = self.resample_image(lung_mask, spacing)
        
        # 应用掩码
        masked_image = resampled_image * resampled_mask
        
        # 保存处理后的图像
        np.save(
            os.path.join(self.output_path, 'images', f'{save_name}.npy'),
            masked_image
        )
        np.save(
            os.path.join(self.output_path, 'masks', f'{save_name}_mask.npy'),
            resampled_mask
        )
        
        processed_data = {
            'image': masked_image,
            'mask': resampled_mask,
            'origin': origin,
            'spacing': new_spacing,
            'name': save_name
        }
        
        return processed_data
    
    def process_all_scans(self, max_scans=None):
        """
        处理所有CT扫描
        
        Args:
            max_scans: 最大处理文件数，None表示处理所有
        """
        # 获取所有.mhd文件
        mhd_files = []
        for root, dirs, files in os.walk(self.data_path):
            for file in files:
                if file.endswith('.mhd'):
                    mhd_files.append(os.path.join(root, file))
        
        # 如果设置了最大处理数，只取前N个
        if max_scans is not None:
            mhd_files = mhd_files[:max_scans]
            print(f"Processing first {len(mhd_files)} of {len(mhd_files)} CT scans (limited for testing)")
        else:
            print(f"Found {len(mhd_files)} CT scans to process")
        
        # 处理每个扫描
        for file_path in tqdm(mhd_files, desc="Processing CT scans"):
            try:
                self.process_single_scan(file_path)
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
                continue
        
        print("All scans processed successfully!")
    
    def create_dataset_csv(self):
        """
        创建数据集CSV文件，包含文件路径和标注信息
        正样本（有结节）标记为1，负样本（无结节）标记为0
        """
        if self.annotations is None:
            print("No annotation file provided")
            return
        
        dataset_info = []
        
        # 获取所有已处理的图像文件
        processed_images = set()
        images_dir = os.path.join(self.output_path, 'images')
        if os.path.exists(images_dir):
            for f in os.listdir(images_dir):
                if f.endswith('.npy'):
                    series_uid = f.replace('.npy', '')
                    processed_images.add(series_uid)
        
        print(f"Found {len(processed_images)} processed images")
        
        # 有标注的样本为正样本（label=1）
        annotated_series = set()
        for _, row in self.annotations.iterrows():
            series_uid = row['seriesuid']
            coord_x, coord_y, coord_z = row['coordX'], row['coordY'], row['coordZ']
            diameter = row['diameter_mm']
            
            image_path = os.path.join(self.output_path, 'images', f'{series_uid}.npy')
            
            if os.path.exists(image_path):
                dataset_info.append({
                    'seriesuid': series_uid,
                    'image_path': image_path,
                    'coordX': coord_x,
                    'coordY': coord_y,
                    'coordZ': coord_z,
                    'diameter_mm': diameter,
                    'label': 1  # 正样本：有结节
                })
                annotated_series.add(series_uid)
        
        # 没有标注的样本为负样本（label=0）
        negative_count = 0
        for series_uid in processed_images:
            if series_uid not in annotated_series:
                image_path = os.path.join(self.output_path, 'images', f'{series_uid}.npy')
                dataset_info.append({
                    'seriesuid': series_uid,
                    'image_path': image_path,
                    'coordX': -1,
                    'coordY': -1,
                    'coordZ': -1,
                    'diameter_mm': 0,
                    'label': 0  # 负样本：无结节
                })
                negative_count += 1
        
        df = pd.DataFrame(dataset_info)
        
        # 添加训练/验证/测试集划分
        from sklearn.model_selection import train_test_split
        
        # 划分比例：训练集60%，验证集20%，测试集20%
        # 先划分出测试集（20%）
        train_val_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['label']
        )
        
        # 再从训练集中划分出验证集（25% -> 占总数据的20%）
        train_df, val_df = train_test_split(
            train_val_df, test_size=0.25, random_state=42, stratify=train_val_df['label']
        )
         
        # 标记split列
        train_df['split'] = 'train'
        val_df['split'] = 'val'
        test_df['split'] = 'test'
        
        # 合并所有数据
        df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        
        # 保存CSV
        df.to_csv(os.path.join(self.output_path, 'dataset_info.csv'), index=False)
        
        # 打印统计信息
        print(f"Dataset CSV created with {len(df)} samples:")
        print(f"  - Positive samples (nodules): {len(df[df['label']==1])}")
        print(f"  - Negative samples (no nodules): {len(df[df['label']==0])}")
        print(f"  - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


class LUNA16DatasetGenerator:
    """
    LUNA16数据集生成器，用于生成训练样本
    """
    
    def __init__(self, preprocessed_path, csv_file, patch_size=64, batch_size=32):
        """
        初始化数据生成器
        
        Args:
            preprocessed_path: 预处理后的数据路径
            csv_file: 数据集CSV文件
            patch_size: patch大小
            batch_size: 批次大小
        """
        self.preprocessed_path = preprocessed_path
        self.patch_size = patch_size
        self.batch_size = batch_size
        
        # 加载数据集信息
        self.dataset_info = pd.read_csv(csv_file)
        
        # 加载所有图像
        self.images = {}
        self.masks = {}
        
        for _, row in self.dataset_info.iterrows():
            series_uid = row['seriesuid']
            image_path = os.path.join(preprocessed_path, 'images', f'{series_uid}.npy')
            mask_path = os.path.join(preprocessed_path, 'masks', f'{series_uid}_mask.npy')
            
            if os.path.exists(image_path):
                self.images[series_uid] = np.load(image_path)
                self.masks[series_uid] = np.load(mask_path)
    
    def generate_positive_samples(self, series_uid, nodule_coords, diameter):
        """
        生成正样本（包含结节的patches）
        """
        image = self.images[series_uid]
        depth, height, width = image.shape
        
        patches = []
        
        # 在结节中心周围采样
        center_z, center_y, center_x = nodule_coords
        
        # 随机偏移
        for _ in range(5):
            offset_z = np.random.randint(-10, 10)
            offset_y = np.random.randint(-10, 10)
            offset_x = np.random.randint(-10, 10)
            
            z = int(center_z + offset_z)
            y = int(center_y + offset_y)
            x = int(center_x + offset_x)
            
            # 确保不超出边界
            z = max(0, min(z, depth - self.patch_size))
            y = max(0, min(y, height - self.patch_size))
            x = max(0, min(x, width - self.patch_size))
            
            patch = image[z:z+self.patch_size, y:y+self.patch_size, x:x+self.patch_size]
            
            if patch.shape == (self.patch_size, self.patch_size, self.patch_size):
                patches.append(patch)
        
        return patches
    
    def generate_negative_samples(self, series_uid, num_samples=5):
        """
        生成负样本（不包含结节的patches）
        """
        image = self.images[series_uid]
        mask = self.masks[series_uid]
        depth, height, width = image.shape
        
        patches = []
        
        for _ in range(num_samples):
            # 随机选择位置
            z = np.random.randint(0, depth - self.patch_size)
            y = np.random.randint(0, height - self.patch_size)
            x = np.random.randint(0, width - self.patch_size)
            
            patch = image[z:z+self.patch_size, y:y+self.patch_size, x:x+self.patch_size]
            patch_mask = mask[z:z+self.patch_size, y:y+self.patch_size, x:x+self.patch_size]
            
            # 确保patch在肺部区域内
            if np.sum(patch_mask) > (self.patch_size ** 3) * 0.3:
                patches.append(patch)
        
        return patches
    
    def data_generator(self):
        """
        数据生成器，用于训练
        """
        while True:
            X_batch = []
            y_batch = []
            
            # 随机选择样本
            indices = np.random.choice(len(self.dataset_info), self.batch_size)
            
            for idx in indices:
                row = self.dataset_info.iloc[idx]
                series_uid = row['seriesuid']
                
                if series_uid not in self.images:
                    continue
                
                # 随机决定生成正样本还是负样本
                if np.random.random() > 0.5:
                    # 生成正样本
                    coords = (row['coordZ'], row['coordY'], row['coordX'])
                    patches = self.generate_positive_samples(
                        series_uid, coords, row['diameter_mm']
                    )
                    label = 1
                else:
                    # 生成负样本
                    patches = self.generate_negative_samples(series_uid)
                    label = 0
                
                if patches:
                    patch = np.random.choice(len(patches))
                    X_batch.append(patches[patch])
                    y_batch.append(label)
            
            if X_batch:
                X_batch = np.array(X_batch)[..., np.newaxis]  # 添加通道维度
                y_batch = np.array(y_batch)
                
                yield X_batch, y_batch


def main():
    """
    主函数，演示数据预处理流程
    """
    # 配置路径
    data_path = "./LUNA16/raw_data"  # 原始数据路径
    output_path = "./LUNA16/processed"  # 输出路径
    annotation_file = "./LUNA16/CSVFILES/annotations.csv"  # 标注文件
    
    # 创建预处理器
    preprocessor = LUNA16Preprocessor(data_path, output_path, annotation_file)
    
    # 处理所有扫描
    preprocessor.process_all_scans()
    
    # 创建数据集CSV
    preprocessor.create_dataset_csv()
    
    print("Data preprocessing completed!")


if __name__ == "__main__":
    main()
