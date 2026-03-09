"""
使用Keras搭建LUNA16肺结节检测模型
包含3D CNN、U-Net等架构
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.layers import (
    Input, Conv3D, MaxPooling3D, UpSampling3D,
    BatchNormalization, Activation, Dropout,
    Flatten, Dense, concatenate, Add, Multiply,
    GlobalAveragePooling3D, Reshape
)
from tensorflow.keras import regularizers
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, 
    TensorBoard, CSVLogger
)
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pandas as pd


class KerasLUNAModel:
    """
    基于Keras的LUNA16肺结节检测模型
    """
    
    def __init__(self, input_shape=(64, 64, 64, 1), num_classes=1):
        """
        初始化模型
        
        Args:
            input_shape: 输入形状 (depth, height, width, channels)
            num_classes: 类别数（二分类为1）
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build_3d_cnn(self, name='3D_CNN'):
        """
        构建简化的3D CNN分类模型（适合小数据集）
        
        改进点：
        1. 减少卷积块数量（4→3）
        2. 减少滤波器数量（32→64→128→256 → 16→32→64）
        3. 使用GlobalAveragePooling替代Flatten+Dense
        4. 增加Dropout率
        5. 减少全连接层参数量
        
        Args:
            name: 模型名称
            
        Returns:
            model: Keras模型
        """
        inputs = Input(shape=self.input_shape, name='input')
        
        # 第一个卷积块 - 使用更少的滤波器
        x = Conv3D(16, (3, 3, 3), padding='same', name='conv1_1')(inputs)
        x = BatchNormalization(name='bn1_1')(x)
        x = Activation('relu', name='relu1_1')(x)
        x = Conv3D(16, (3, 3, 3), padding='same', name='conv1_2')(x)
        x = BatchNormalization(name='bn1_2')(x)
        x = Activation('relu', name='relu1_2')(x)
        x = MaxPooling3D((2, 2, 2), name='pool1')(x)
        x = Dropout(0.2, name='dropout1')(x)
        
        # 第二个卷积块
        x = Conv3D(32, (3, 3, 3), padding='same', name='conv2_1')(x)
        x = BatchNormalization(name='bn2_1')(x)
        x = Activation('relu', name='relu2_1')(x)
        x = Conv3D(32, (3, 3, 3), padding='same', name='conv2_2')(x)
        x = BatchNormalization(name='bn2_2')(x)
        x = Activation('relu', name='relu2_2')(x)
        x = MaxPooling3D((2, 2, 2), name='pool2')(x)
        x = Dropout(0.3, name='dropout2')(x)
        
        # 第三个卷积块（减少一个卷积块）
        x = Conv3D(64, (3, 3, 3), padding='same', name='conv3_1')(x)
        x = BatchNormalization(name='bn3_1')(x)
        x = Activation('relu', name='relu3_1')(x)
        x = Conv3D(64, (3, 3, 3), padding='same', name='conv3_2')(x)
        x = BatchNormalization(name='bn3_2')(x)
        x = Activation('relu', name='relu3_2')(x)
        x = MaxPooling3D((2, 2, 2), name='pool3')(x)
        x = Dropout(0.4, name='dropout3')(x)
        
        # 使用GlobalAveragePooling替代Flatten（大幅减少参数量）
        x = GlobalAveragePooling3D(name='global_avg_pool')(x)
        
        # 简化的全连接层
        x = Dense(64, name='fc1')(x)  # 从512减少到64
        x = BatchNormalization(name='bn_fc1')(x)
        x = Activation('relu', name='relu_fc1')(x)
        x = Dropout(0.5, name='dropout_fc1')(x)
        
        # 输出层
        if self.num_classes == 1:
            outputs = Dense(1, activation='sigmoid', name='output')(x)
        else:
            outputs = Dense(self.num_classes, activation='softmax', name='output')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name=name)
        self.model = model
        
        # 打印模型参数量
        total_params = model.count_params()
        print(f"模型总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
        
        return model
    
    def build_3d_unet(self, name='3D_U-Net'):
        """
        构建3D U-Net分类模型（使用编码器部分）
        添加L2正则化以稳定训练

        Args:
            name: 模型名称

        Returns:
            model: Keras模型
        """
        # L2正则化系数
        l2_reg = 0.001

        inputs = Input(shape=self.input_shape, name='input')

        # 编码器（使用U-Net的编码器部分作为特征提取器）
        # 第一层
        c1 = Conv3D(32, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='enc1_1')(inputs)
        c1 = BatchNormalization(name='bn1')(c1)
        c1 = Activation('relu', name='relu1')(c1)
        c1 = Conv3D(32, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='enc1_2')(c1)
        c1 = BatchNormalization(name='bn1_2')(c1)
        c1 = Activation('relu', name='relu1_2')(c1)
        p1 = MaxPooling3D((2, 2, 2), name='pool1')(c1)
        p1 = Dropout(0.2, name='dropout1')(p1)

        # 第二层
        c2 = Conv3D(64, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='enc2_1')(p1)
        c2 = BatchNormalization(name='bn2')(c2)
        c2 = Activation('relu', name='relu2')(c2)
        c2 = Conv3D(64, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='enc2_2')(c2)
        c2 = BatchNormalization(name='bn2_2')(c2)
        c2 = Activation('relu', name='relu2_2')(c2)
        p2 = MaxPooling3D((2, 2, 2), name='pool2')(c2)
        p2 = Dropout(0.3, name='dropout2')(p2)

        # 第三层
        c3 = Conv3D(128, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='enc3_1')(p2)
        c3 = BatchNormalization(name='bn3')(c3)
        c3 = Activation('relu', name='relu3')(c3)
        c3 = Conv3D(128, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='enc3_2')(c3)
        c3 = BatchNormalization(name='bn3_2')(c3)
        c3 = Activation('relu', name='relu3_2')(c3)
        p3 = MaxPooling3D((2, 2, 2), name='pool3')(c3)
        p3 = Dropout(0.4, name='dropout3')(p3)

        # 第四层（瓶颈层）
        c4 = Conv3D(256, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='bottleneck_1')(p3)
        c4 = BatchNormalization(name='bn4')(c4)
        c4 = Activation('relu', name='relu4')(c4)
        c4 = Conv3D(256, (3, 3, 3), padding='same', kernel_regularizer=regularizers.l2(l2_reg), name='bottleneck_2')(c4)
        c4 = BatchNormalization(name='bn4_2')(c4)
        c4 = Activation('relu', name='relu4_2')(c4)

        # 全局平均池化
        x = GlobalAveragePooling3D(name='global_avg_pool')(c4)

        # 全连接层
        x = Dense(128, kernel_regularizer=regularizers.l2(l2_reg), name='fc1')(x)
        x = BatchNormalization(name='bn_fc1')(x)
        x = Activation('relu', name='relu_fc1')(x)
        x = Dropout(0.5, name='dropout_fc1')(x)

        # 输出层
        if self.num_classes == 1:
            outputs = Dense(1, activation='sigmoid', name='output')(x)
        else:
            outputs = Dense(self.num_classes, activation='softmax', name='output')(x)

        model = Model(inputs=inputs, outputs=outputs, name=name)
        self.model = model

        # 打印模型参数量
        total_params = model.count_params()
        print(f"模型总参数量: {total_params:,} ({total_params/1e6:.2f}M)")

        return model
    
    def build_resnet_3d(self, name='3D_ResNet'):
        """
        构建3D ResNet模型
        
        Args:
            name: 模型名称
            
        Returns:
            model: Keras模型
        """
        def residual_block(x, filters, kernel_size=(3, 3, 3), stride=1, name='res'):
            """残差块"""
            shortcut = x
            
            # 第一个卷积
            x = Conv3D(filters, kernel_size, strides=stride, padding='same', name=f'{name}_conv1')(x)
            x = BatchNormalization(name=f'{name}_bn1')(x)
            x = Activation('relu', name=f'{name}_relu1')(x)
            
            # 第二个卷积
            x = Conv3D(filters, kernel_size, padding='same', name=f'{name}_conv2')(x)
            x = BatchNormalization(name=f'{name}_bn2')(x)
            
            # 如果维度不匹配，调整shortcut
            if shortcut.shape[-1] != filters or stride != 1:
                shortcut = Conv3D(filters, (1, 1, 1), strides=stride, padding='same', name=f'{name}_shortcut')(shortcut)
                shortcut = BatchNormalization(name=f'{name}_bn_shortcut')(shortcut)
            
            # 残差连接
            x = Add(name=f'{name}_add')([x, shortcut])
            x = Activation('relu', name=f'{name}_relu2')(x)
            
            return x
        
        inputs = Input(shape=self.input_shape, name='input')
        
        # 初始卷积
        x = Conv3D(64, (7, 7, 7), strides=2, padding='same', name='conv1')(inputs)
        x = BatchNormalization(name='bn1')(x)
        x = Activation('relu', name='relu1')(x)
        x = MaxPooling3D((3, 3, 3), strides=2, padding='same', name='pool1')(x)
        
        # 残差块组1
        x = residual_block(x, 64, name='res2_1')
        x = residual_block(x, 64, name='res2_2')
        
        # 残差块组2
        x = residual_block(x, 128, stride=2, name='res3_1')
        x = residual_block(x, 128, name='res3_2')
        
        # 残差块组3
        x = residual_block(x, 256, stride=2, name='res4_1')
        x = residual_block(x, 256, name='res4_2')
        
        # 残差块组4
        x = residual_block(x, 512, stride=2, name='res5_1')
        x = residual_block(x, 512, name='res5_2')
        
        # 全局平均池化
        x = GlobalAveragePooling3D(name='global_avg_pool')(x)
        
        # 全连接层
        x = Dense(512, activation='relu', name='fc1')(x)
        x = Dropout(0.5, name='dropout1')(x)
        x = Dense(256, activation='relu', name='fc2')(x)
        x = Dropout(0.5, name='dropout2')(x)
        
        # 输出层
        if self.num_classes == 1:
            outputs = Dense(1, activation='sigmoid', name='output')(x)
        else:
            outputs = Dense(self.num_classes, activation='softmax', name='output')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name=name)
        self.model = model
        
        return model
    
    def compile_model(self, learning_rate=0.001, loss='binary_crossentropy', metrics=None, class_weight=None):
        """
        编译模型
        
        Args:
            learning_rate: 学习率
            loss: 损失函数
            metrics: 评估指标
            class_weight: 类别权重，用于处理类别不平衡
        """
        if metrics is None:
            metrics = ['accuracy', tf.keras.metrics.AUC(name='auc')]
        
        optimizer = Adam(learning_rate=learning_rate)
        
        # 如果有类别权重，使用加权损失函数
        if class_weight is not None:
            # 创建加权二元交叉熵损失
            def weighted_binary_crossentropy(y_true, y_pred):
                # 计算基础二元交叉熵
                bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
                # 应用类别权重
                # 假设class_weight = {0: weight_neg, 1: weight_pos}
                weight_vector = y_true * class_weight.get(1, 1.0) + (1 - y_true) * class_weight.get(0, 1.0)
                weighted_bce = tf.reduce_mean(bce * weight_vector)
                return weighted_bce
            
            loss = weighted_binary_crossentropy
            print(f"使用类别权重: {class_weight}")
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        print("Model compiled successfully!")
        self.model.summary()
    
    def get_callbacks(self, model_path='models', log_dir='logs'):
        """
        获取训练回调函数
        
        Args:
            model_path: 模型保存路径
            log_dir: 日志目录
            
        Returns:
            callbacks_list: 回调函数列表
        """
        os.makedirs(model_path, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        callbacks_list = [
            # 模型检查点
            ModelCheckpoint(
                os.path.join(model_path, 'best_model.keras'),
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            
            # 早停 - 使用更小的patience避免过拟合
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1,
                mode='min'
            ),
            
            # 学习率调整 - 使用val_loss监控，更敏感
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-6,
                verbose=1,
                mode='min'
            ),
            
            # TensorBoard
            TensorBoard(
                log_dir=log_dir,
                histogram_freq=1,
                write_graph=True
            ),
            
            # CSV日志
            CSVLogger(
                os.path.join(log_dir, 'training_log.csv'),
                append=True
            )
        ]
        
        return callbacks_list
    
    def train(self, train_generator, val_generator, epochs=100, steps_per_epoch=100, 
              validation_steps=20, callbacks_list=None):
        """
        训练模型
        
        Args:
            train_generator: 训练数据生成器
            val_generator: 验证数据生成器
            epochs: 训练轮数
            steps_per_epoch: 每轮步数
            validation_steps: 验证步数
            callbacks_list: 回调函数列表
            
        Returns:
            history: 训练历史
        """
        if callbacks_list is None:
            callbacks_list = self.get_callbacks()
        
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=val_generator,
            validation_steps=validation_steps,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, test_generator, steps=50):
        """
        评估模型
        
        Args:
            test_generator: 测试数据生成器
            steps: 测试步数
            
        Returns:
            results: 评估结果
        """
        results = self.model.evaluate(test_generator, steps=steps, verbose=1)
        return results
    
    def predict(self, X):
        """
        预测
        
        Args:
            X: 输入数据
            
        Returns:
            predictions: 预测结果
        """
        return self.model.predict(X)
    
    def save_model(self, filepath):
        """
        保存模型
        
        Args:
            filepath: 保存路径
        """
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        加载模型
        
        Args:
            filepath: 模型路径
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def plot_training_history(self, save_path=None):
        """
        绘制训练历史
        
        Args:
            save_path: 保存路径
        """
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 损失曲线
        axes[0, 0].plot(self.history.history['loss'], label='Train Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 准确率曲线
        axes[0, 1].plot(self.history.history['accuracy'], label='Train Accuracy')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Val Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # AUC曲线
        if 'auc' in self.history.history:
            axes[1, 0].plot(self.history.history['auc'], label='Train AUC')
            axes[1, 0].plot(self.history.history['val_auc'], label='Val AUC')
            axes[1, 0].set_title('Model AUC')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('AUC')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # 学习率曲线
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'], label='Learning Rate')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_model_architecture(self, save_path='model_architecture.png'):
        """
        绘制模型架构图
        
        Args:
            save_path: 保存路径
        """
        plot_model(
            self.model,
            to_file=save_path,
            show_shapes=True,
            show_layer_names=True,
            rankdir='TB'
        )
        print(f"Model architecture plot saved to {save_path}")


def create_dummy_data(num_samples=1000, input_shape=(64, 64, 64, 1)):
    """
    创建虚拟数据用于测试
    
    Args:
        num_samples: 样本数量
        input_shape: 输入形状
        
    Returns:
        X, y: 数据和标签
    """
    X = np.random.randn(num_samples, *input_shape).astype(np.float32)
    y = np.random.randint(0, 2, num_samples).astype(np.float32)
    return X, y


def main():
    """
    主函数，演示Keras模型构建和训练
    """
    print("=" * 60)
    print("Keras LUNA16 Model Training Demo")
    print("=" * 60)
    
    # 设置参数
    input_shape = (64, 64, 64, 1)
    batch_size = 4
    epochs = 10
    
    # 创建模型
    model = KerasLUNAModel(input_shape=input_shape)
    
    # 构建3D CNN模型
    print("\nBuilding 3D CNN model...")
    model.build_3d_cnn()
    model.compile_model(learning_rate=0.001)
    
    # 创建虚拟数据
    print("\nCreating dummy data...")
    X_train, y_train = create_dummy_data(200, input_shape)
    X_val, y_val = create_dummy_data(40, input_shape)
    
    # 创建数据生成器
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_dataset = train_dataset.shuffle(buffer_size=100).batch(batch_size)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_dataset = val_dataset.batch(batch_size)

    # 获取回调函数
    callbacks_list = model.get_callbacks()
    
    # 训练模型
    print("\nTraining model...")
    history = model.train(
        train_dataset,
        val_dataset,
        epochs=epochs,
        steps_per_epoch=len(X_train) // batch_size,
        validation_steps=len(X_val) // batch_size,
        callbacks_list=callbacks_list
    )
    
    # 绘制训练历史
    print("\nPlotting training history...")
    model.plot_training_history('keras_training_history.png')
    
    # 保存模型
    model.save_model('keras_luna_model.keras')
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
