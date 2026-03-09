# LUNA16肺结节检测系统

基于深度学习的肺部CT图像肺结节检测系统，支持Keras、TensorFlow和PyTorch三个主流深度学习框架。

## 项目特点

- **多框架支持**: 同时支持Keras、TensorFlow和PyTorch
- **模块化设计**: 清晰的模块划分，易于扩展和维护
- **统一接口**: 所有模型继承自基类，接口统一
- **配置驱动**: 使用YAML配置文件管理项目参数
- **完整流程**: 包含数据预处理、模型训练、评估和可视化
- **日志系统**: 完善的日志记录和彩色输出

## 项目结构

```
luna16/
├── config.yaml                 # 项目配置文件
├── main.py                     # 主程序入口
├── requirements.txt            # 项目依赖
├── README.md                   # 项目说明文档
│
├── data/                       # 数据模块
│   ├── __init__.py
│   ├── data_loader.py         # 数据加载器
│   └── preprocessing.py       # 数据预处理
│
├── models/                     # 模型模块
│   ├── __init__.py
│   ├── base_model.py          # 模型基类
│   ├── keras_models.py        # Keras模型实现
│   ├── tf_models.py           # TensorFlow模型实现
│   └── torch_models.py        # PyTorch模型实现
│
├── utils/                      # 工具模块
│   ├── __init__.py
│   ├── config.py              # 配置管理
│   ├── logger.py              # 日志管理
│   ├── metrics.py             # 评估指标
│   └── helpers.py             # 辅助函数
│
├── trainers/                   # 训练器模块
│   ├── __init__.py
│   ├── base_trainer.py        # 训练器基类
│   ├── keras_trainer.py       # Keras训练器
│   ├── tf_trainer.py          # TensorFlow训练器
│   └── torch_trainer.py       # PyTorch训练器
│
├── evaluators/                 # 评估模块
│   ├── __init__.py
│   └── evaluator.py           # 模型评估器
│
├── visualizers/                # 可视化模块
│   ├── __init__.py
│   └── visualizer.py          # 结果可视化
│
├── data/                       # 数据目录
│   ├── LUNA16/                # LUNA16原始数据
│   └── processed/             # 预处理后的数据
│
├── models/                     # 模型保存目录
├── logs/                       # 日志目录
├── outputs/                    # 输出结果目录
└── visualizations/             # 可视化结果目录
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 交互式模式

```bash
python main.py
```

### 2. 命令行模式

```bash
# 数据预处理
python main.py --mode 1

# Keras训练
python main.py --mode 2

# TensorFlow训练
python main.py --mode 3

# PyTorch训练
python main.py --mode 4

# 模型评估
python main.py --mode 5

# 模型对比
python main.py --mode 6

# 运行全部流程
python main.py --mode 7
```

## 配置文件说明

项目使用`config.yaml`进行配置管理，主要配置项包括：

### 数据路径配置
```yaml
paths:
  raw_data: "./data/LUNA16/raw"
  processed_data: "./data/processed"
  models: "./models"
  logs: "./logs"
```

### 模型配置
```yaml
model:
  input_shape: [64, 64, 64, 1]
  num_classes: 1
  architecture: "cnn"  # cnn, unet, resnet
```

### 训练配置
```yaml
training:
  batch_size: 4
  epochs: 100
  learning_rate: 0.001
  optimizer: "adam"
```

## 模型架构

### 1. 3D CNN
- 4层3D卷积 + 批归一化 + 最大池化
- 2层全连接 + Dropout
- 输出层使用Sigmoid激活

### 2. 3D U-Net
- 编码器：4层卷积 + 下采样
- 瓶颈层：2层卷积
- 解码器：4层上采样 + 跳跃连接
- 输出层使用Sigmoid激活

### 3. 3D ResNet
- 初始卷积 + 最大池化
- 4组残差块（每组2个残差块）
- 全局平均池化
- 全连接层 + Dropout

## 数据预处理流程

1. **加载数据**: 从.mhd文件读取CT图像
2. **归一化**: HU值从[-1000, 400]映射到[0, 1]
3. **重采样**: 统一体素间距到1mm×1mm×1mm
4. **肺部分割**: 使用形态学操作提取肺部区域
5. **Patch提取**: 生成64×64×64的3D patches
6. **数据增强**: 旋转、翻转、缩放、添加噪声

## 评估指标

- **Accuracy**: 准确率
- **Precision**: 精确率
- **Recall/Sensitivity**: 召回率/灵敏度
- **Specificity**: 特异度
- **F1-Score**: F1分数
- **AUC**: ROC曲线下面积
- **Dice Coefficient**: Dice系数（分割任务）
- **IoU**: 交并比（分割任务）

## 日志系统

项目使用彩色日志输出，支持以下功能：
- 控制台彩色输出
- 日志文件自动保存
- 不同模块的日志分类
- 日志级别控制

## 扩展开发

### 添加新的模型架构

1. 在`models/`目录下创建新的模型文件
2. 继承`BaseModel`基类
3. 实现必要的方法：`build()`, `compile()`, `train()`, `evaluate()`, `predict()`, `save()`, `load()`

### 添加新的评估指标

1. 在`utils/metrics.py`中添加指标计算函数
2. 在`MetricsCalculator`类中添加相应的计算方法

### 添加新的数据增强方法

1. 在`data/data_loader.py`的`DataAugmentation`类中添加新的变换方法

## 注意事项

1. **数据路径**: 请根据实际数据位置修改`config.yaml`中的路径配置
2. **GPU内存**: 3D模型需要较大的GPU内存，建议调整批次大小
3. **训练时间**: 完整训练需要较长时间，建议使用GPU加速
4. **数据格式**: 确保LUNA16数据为.mhd格式

## 常见问题

### Q: 如何修改模型输入大小？
A: 修改`config.yaml`中的`model.input_shape`参数。

### Q: 如何添加新的数据增强方法？
A: 在`data/data_loader.py`的`DataAugmentation`类中添加新的变换方法。

### Q: 如何保存训练好的模型？
A: 模型会自动保存到`config.yaml`中配置的`paths.models`目录。

### Q: 如何查看训练日志？
A: 日志文件保存在`logs/`目录下，同时也会在控制台输出。

## 参考文献

1. Setio, A. A., et al. (2017). Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images. Medical Image Analysis, 42, 1-13.

2. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.

3. He, K., et al. (2016). Deep Residual Learning for Image Recognition. CVPR.

4. LUNA16 Challenge: https://luna16.grand-challenge.org/

## 许可证

MIT License

## 联系方式

如有问题或建议，欢迎提交Issue或Pull Request。
