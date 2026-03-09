"""
使用TensorFlow（底层API）搭建LUNA16肺结节检测模型
展示如何使用TensorFlow底层API构建和训练模型
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import pandas as pd
from datetime import datetime


class TensorFlowLUNAModel:
    """
    基于TensorFlow底层API的LUNA16肺结节检测模型
    """
    
    def __init__(self, input_shape=(64, 64, 64, 1), num_classes=1):
        """
        初始化模型
        
        Args:
            input_shape: 输入形状
            num_classes: 类别数
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.optimizer = None
        self.loss_object = None
        self.train_loss = tf.keras.metrics.Mean(name='train_loss')
        self.train_accuracy = tf.keras.metrics.BinaryAccuracy(name='train_accuracy')
        self.train_auc = tf.keras.metrics.AUC(name='train_auc')
        self.val_loss = tf.keras.metrics.Mean(name='val_loss')
        self.val_accuracy = tf.keras.metrics.BinaryAccuracy(name='val_accuracy')
        self.val_auc = tf.keras.metrics.AUC(name='val_auc')
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'train_auc': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_auc': []
        }
    
    def conv3d_block(self, inputs, filters, kernel_size=3, strides=1, 
                     padding='same', activation='relu', name='conv'):
        """
        3D卷积块
        
        Args:
            inputs: 输入张量
            filters: 滤波器数量
            kernel_size: 卷积核大小
            strides: 步长
            padding: 填充方式
            activation: 激活函数
            name: 层名称
            
        Returns:
            x: 输出张量
        """
        x = tf.keras.layers.Conv3D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            name=f'{name}_conv'
        )(inputs)
        
        x = tf.keras.layers.BatchNormalization(name=f'{name}_bn')(x)
        
        if activation:
            x = tf.keras.layers.Activation(activation, name=f'{name}_act')(x)
        
        return x
    
    def build_3d_cnn_functional(self, name='TF_3D_CNN'):
        """
        使用Functional API构建3D CNN
        
        Args:
            name: 模型名称
            
        Returns:
            model: TensorFlow模型
        """
        inputs = tf.keras.Input(shape=self.input_shape, name='input')
        
        # 卷积块1
        x = self.conv3d_block(inputs, 32, name='conv1_1')
        x = self.conv3d_block(x, 32, name='conv1_2')
        x = tf.keras.layers.MaxPooling3D((2, 2, 2), name='pool1')(x)
        x = tf.keras.layers.Dropout(0.25, name='dropout1')(x)
        
        # 卷积块2
        x = self.conv3d_block(x, 64, name='conv2_1')
        x = self.conv3d_block(x, 64, name='conv2_2')
        x = tf.keras.layers.MaxPooling3D((2, 2, 2), name='pool2')(x)
        x = tf.keras.layers.Dropout(0.25, name='dropout2')(x)
        
        # 卷积块3
        x = self.conv3d_block(x, 128, name='conv3_1')
        x = self.conv3d_block(x, 128, name='conv3_2')
        x = tf.keras.layers.MaxPooling3D((2, 2, 2), name='pool3')(x)
        x = tf.keras.layers.Dropout(0.25, name='dropout3')(x)
        
        # 卷积块4
        x = self.conv3d_block(x, 256, name='conv4_1')
        x = self.conv3d_block(x, 256, name='conv4_2')
        x = tf.keras.layers.MaxPooling3D((2, 2, 2), name='pool4')(x)
        x = tf.keras.layers.Dropout(0.25, name='dropout4')(x)
        
        # 全连接层
        x = tf.keras.layers.Flatten(name='flatten')(x)
        x = tf.keras.layers.Dense(512, name='fc1')(x)
        x = tf.keras.layers.BatchNormalization(name='bn_fc1')(x)
        x = tf.keras.layers.Activation('relu', name='relu_fc1')(x)
        x = tf.keras.layers.Dropout(0.5, name='dropout_fc1')(x)
        
        x = tf.keras.layers.Dense(256, name='fc2')(x)
        x = tf.keras.layers.BatchNormalization(name='bn_fc2')(x)
        x = tf.keras.layers.Activation('relu', name='relu_fc2')(x)
        x = tf.keras.layers.Dropout(0.5, name='dropout_fc2')(x)
        
        # 输出层
        if self.num_classes == 1:
            outputs = tf.keras.layers.Dense(1, activation='sigmoid', name='output')(x)
        else:
            outputs = tf.keras.layers.Dense(self.num_classes, activation='softmax', name='output')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name=name)
        self.model = model
        
        return model
    
    def build_3d_unet_functional(self, name='TF_3D_U-Net'):
        """
        使用Functional API构建3D U-Net
        
        Args:
            name: 模型名称
            
        Returns:
            model: TensorFlow模型
        """
        inputs = tf.keras.Input(shape=self.input_shape, name='input')
        
        # 编码器
        # 第一层
        c1 = self.conv3d_block(inputs, 32, name='enc1_1')
        c1 = self.conv3d_block(c1, 32, name='enc1_2')
        p1 = tf.keras.layers.MaxPooling3D((2, 2, 2), name='pool1')(c1)
        
        # 第二层
        c2 = self.conv3d_block(p1, 64, name='enc2_1')
        c2 = self.conv3d_block(c2, 64, name='enc2_2')
        p2 = tf.keras.layers.MaxPooling3D((2, 2, 2), name='pool2')(c2)
        
        # 第三层
        c3 = self.conv3d_block(p2, 128, name='enc3_1')
        c3 = self.conv3d_block(c3, 128, name='enc3_2')
        p3 = tf.keras.layers.MaxPooling3D((2, 2, 2), name='pool3')(c3)
        
        # 瓶颈层
        c4 = self.conv3d_block(p3, 256, name='bottleneck_1')
        c4 = self.conv3d_block(c4, 256, name='bottleneck_2')
        
        # 解码器
        # 第三层上采样
        u3 = tf.keras.layers.UpSampling3D((2, 2, 2), name='up3')(c4)
        u3 = tf.keras.layers.concatenate([u3, c3], name='concat3')
        c5 = self.conv3d_block(u3, 128, name='dec3_1')
        c5 = self.conv3d_block(c5, 128, name='dec3_2')
        
        # 第二层上采样
        u2 = tf.keras.layers.UpSampling3D((2, 2, 2), name='up2')(c5)
        u2 = tf.keras.layers.concatenate([u2, c2], name='concat2')
        c6 = self.conv3d_block(u2, 64, name='dec2_1')
        c6 = self.conv3d_block(c6, 64, name='dec2_2')
        
        # 第一层上采样
        u1 = tf.keras.layers.UpSampling3D((2, 2, 2), name='up1')(c6)
        u1 = tf.keras.layers.concatenate([u1, c1], name='concat1')
        c7 = self.conv3d_block(u1, 32, name='dec1_1')
        c7 = self.conv3d_block(c7, 32, name='dec1_2')
        
        # 输出层
        outputs = tf.keras.layers.Conv3D(1, (1, 1, 1), activation='sigmoid', name='output')(c7)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name=name)
        self.model = model
        
        return model
    
    def build_custom_model_subclassing(self, name='TF_Custom_3D_CNN'):
        """
        使用Model Subclassing构建自定义模型
        
        Args:
            name: 模型名称
            
        Returns:
            model: TensorFlow模型
        """
        class Custom3DCNN(tf.keras.Model):
            def __init__(self, num_classes=1):
                super(Custom3DCNN, self).__init__(name=name)
                self.num_classes = num_classes
                
                # 卷积层
                self.conv1_1 = tf.keras.layers.Conv3D(32, 3, padding='same', activation='relu')
                self.bn1_1 = tf.keras.layers.BatchNormalization()
                self.conv1_2 = tf.keras.layers.Conv3D(32, 3, padding='same', activation='relu')
                self.bn1_2 = tf.keras.layers.BatchNormalization()
                self.pool1 = tf.keras.layers.MaxPooling3D(2)
                self.dropout1 = tf.keras.layers.Dropout(0.25)
                
                self.conv2_1 = tf.keras.layers.Conv3D(64, 3, padding='same', activation='relu')
                self.bn2_1 = tf.keras.layers.BatchNormalization()
                self.conv2_2 = tf.keras.layers.Conv3D(64, 3, padding='same', activation='relu')
                self.bn2_2 = tf.keras.layers.BatchNormalization()
                self.pool2 = tf.keras.layers.MaxPooling3D(2)
                self.dropout2 = tf.keras.layers.Dropout(0.25)
                
                self.conv3_1 = tf.keras.layers.Conv3D(128, 3, padding='same', activation='relu')
                self.bn3_1 = tf.keras.layers.BatchNormalization()
                self.conv3_2 = tf.keras.layers.Conv3D(128, 3, padding='same', activation='relu')
                self.bn3_2 = tf.keras.layers.BatchNormalization()
                self.pool3 = tf.keras.layers.MaxPooling3D(2)
                self.dropout3 = tf.keras.layers.Dropout(0.25)
                
                # 全连接层
                self.flatten = tf.keras.layers.Flatten()
                self.fc1 = tf.keras.layers.Dense(512, activation='relu')
                self.bn_fc1 = tf.keras.layers.BatchNormalization()
                self.dropout_fc1 = tf.keras.layers.Dropout(0.5)
                
                self.fc2 = tf.keras.layers.Dense(256, activation='relu')
                self.bn_fc2 = tf.keras.layers.BatchNormalization()
                self.dropout_fc2 = tf.keras.layers.Dropout(0.5)
                
                # 输出层
                if num_classes == 1:
                    self.output_layer = tf.keras.layers.Dense(1, activation='sigmoid')
                else:
                    self.output_layer = tf.keras.layers.Dense(num_classes, activation='softmax')
            
            def call(self, inputs, training=False):
                # 卷积块1
                x = self.conv1_1(inputs)
                x = self.bn1_1(x, training=training)
                x = self.conv1_2(x)
                x = self.bn1_2(x, training=training)
                x = self.pool1(x)
                x = self.dropout1(x, training=training)
                
                # 卷积块2
                x = self.conv2_1(x)
                x = self.bn2_1(x, training=training)
                x = self.conv2_2(x)
                x = self.bn2_2(x, training=training)
                x = self.pool2(x)
                x = self.dropout2(x, training=training)
                
                # 卷积块3
                x = self.conv3_1(x)
                x = self.bn3_1(x, training=training)
                x = self.conv3_2(x)
                x = self.bn3_2(x, training=training)
                x = self.pool3(x)
                x = self.dropout3(x, training=training)
                
                # 全连接层
                x = self.flatten(x)
                x = self.fc1(x)
                x = self.bn_fc1(x, training=training)
                x = self.dropout_fc1(x, training=training)
                
                x = self.fc2(x)
                x = self.bn_fc2(x, training=training)
                x = self.dropout_fc2(x, training=training)
                
                # 输出
                return self.output_layer(x)
            
            def get_config(self):
                config = super(Custom3DCNN, self).get_config()
                config.update({'num_classes': self.num_classes})
                return config
        
        model = Custom3DCNN(num_classes=self.num_classes)
        self.model = model
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """
        编译模型
        
        Args:
            learning_rate: 学习率
        """
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        if self.num_classes == 1:
            self.loss_object = tf.keras.losses.BinaryCrossentropy()
        else:
            self.loss_object = tf.keras.losses.SparseCategoricalCrossentropy()
        
        print("Model compiled successfully!")
        if hasattr(self.model, 'summary'):
            self.model.summary()
    
    @tf.function
    def train_step(self, images, labels):
        """
        单步训练
        
        Args:
            images: 输入图像
            labels: 标签
            
        Returns:
            loss: 损失值
        """
        with tf.GradientTape() as tape:
            # 前向传播
            predictions = self.model(images, training=True)
            
            # 计算损失
            loss = self.loss_object(labels, predictions)
        
        # 计算梯度
        gradients = tape.gradient(loss, self.model.trainable_variables)
        
        # 应用梯度
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        # 更新指标
        self.train_loss(loss)
        self.train_accuracy(labels, predictions)
        self.train_auc(labels, predictions)
        
        return loss
    
    @tf.function
    def val_step(self, images, labels):
        """
        单步验证
        
        Args:
            images: 输入图像
            labels: 标签
            
        Returns:
            loss: 损失值
        """
        # 前向传播
        predictions = self.model(images, training=False)
        
        # 计算损失
        loss = self.loss_object(labels, predictions)
        
        # 更新指标
        self.val_loss(loss)
        self.val_accuracy(labels, predictions)
        self.val_auc(labels, predictions)
        
        return loss
    
    def train(self, train_dataset, val_dataset, epochs=100):
        """
        训练模型
        
        Args:
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            epochs: 训练轮数
            
        Returns:
            history: 训练历史
        """
        print(f"\nStarting training for {epochs} epochs...")
        print("=" * 60)
        
        for epoch in range(epochs):
            # 重置指标
            self.train_loss.reset_states()
            self.train_accuracy.reset_states()
            self.train_auc.reset_states()
            self.val_loss.reset_states()
            self.val_accuracy.reset_states()
            self.val_auc.reset_states()
            
            # 训练阶段
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 40)
            
            for step, (images, labels) in enumerate(train_dataset):
                loss = self.train_step(images, labels)
                
                if step % 10 == 0:
                    print(f"Step {step}: Loss = {self.train_loss.result():.4f}, "
                          f"Accuracy = {self.train_accuracy.result():.4f}, "
                          f"AUC = {self.train_auc.result():.4f}")
            
            # 验证阶段
            for images, labels in val_dataset:
                self.val_step(images, labels)
            
            # 打印结果
            print(f"\nEpoch {epoch + 1} Results:")
            print(f"Train - Loss: {self.train_loss.result():.4f}, "
                  f"Accuracy: {self.train_accuracy.result():.4f}, "
                  f"AUC: {self.train_auc.result():.4f}")
            print(f"Val   - Loss: {self.val_loss.result():.4f}, "
                  f"Accuracy: {self.val_accuracy.result():.4f}, "
                  f"AUC: {self.val_auc.result():.4f}")
            
            # 保存历史
            self.history['train_loss'].append(float(self.train_loss.result()))
            self.history['train_accuracy'].append(float(self.train_accuracy.result()))
            self.history['train_auc'].append(float(self.train_auc.result()))
            self.history['val_loss'].append(float(self.val_loss.result()))
            self.history['val_accuracy'].append(float(self.val_accuracy.result()))
            self.history['val_auc'].append(float(self.val_auc.result()))
        
        print("\n" + "=" * 60)
        print("Training completed!")
        print("=" * 60)
        
        return self.history
    
    def evaluate(self, test_dataset):
        """
        评估模型
        
        Args:
            test_dataset: 测试数据集
            
        Returns:
            results: 评估结果字典
        """
        test_loss = tf.keras.metrics.Mean(name='test_loss')
        test_accuracy = tf.keras.metrics.BinaryAccuracy(name='test_accuracy')
        test_auc = tf.keras.metrics.AUC(name='test_auc')
        
        all_predictions = []
        all_labels = []
        
        for images, labels in test_dataset:
            predictions = self.model(images, training=False)
            loss = self.loss_object(labels, predictions)
            
            test_loss(loss)
            test_accuracy(labels, predictions)
            test_auc(labels, predictions)
            
            all_predictions.extend(predictions.numpy())
            all_labels.extend(labels.numpy())
        
        results = {
            'loss': float(test_loss.result()),
            'accuracy': float(test_accuracy.result()),
            'auc': float(test_auc.result()),
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels)
        }
        
        print("\nTest Results:")
        print(f"Loss: {results['loss']:.4f}")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"AUC: {results['auc']:.4f}")
        
        return results
    
    def predict(self, X):
        """
        预测
        
        Args:
            X: 输入数据
            
        Returns:
            predictions: 预测结果
        """
        return self.model(X, training=False).numpy()
    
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
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def plot_training_history(self, save_path=None):
        """
        绘制训练历史
        
        Args:
            save_path: 保存路径
        """
        if not self.history['train_loss']:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs_range = range(1, len(self.history['train_loss']) + 1)
        
        # 损失曲线
        axes[0, 0].plot(epochs_range, self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(epochs_range, self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 准确率曲线
        axes[0, 1].plot(epochs_range, self.history['train_accuracy'], label='Train Accuracy')
        axes[0, 1].plot(epochs_range, self.history['val_accuracy'], label='Val Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # AUC曲线
        axes[1, 0].plot(epochs_range, self.history['train_auc'], label='Train AUC')
        axes[1, 0].plot(epochs_range, self.history['val_auc'], label='Val AUC')
        axes[1, 0].set_title('Model AUC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_pred, save_path=None):
        """
        绘制ROC曲线
        
        Args:
            y_true: 真实标签
            y_pred: 预测概率
            save_path: 保存路径
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred)
        auc_score = roc_auc_score(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        
        plt.show()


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
    主函数，演示TensorFlow模型构建和训练
    """
    print("=" * 60)
    print("TensorFlow LUNA16 Model Training Demo")
    print("=" * 60)
    
    # 设置参数
    input_shape = (64, 64, 64, 1)
    batch_size = 4
    epochs = 10
    
    # 创建模型
    model = TensorFlowLUNAModel(input_shape=input_shape)
    
    # 构建模型（使用Functional API）
    print("\nBuilding 3D CNN model using Functional API...")
    model.build_3d_cnn_functional()
    model.compile_model(learning_rate=0.001)
    
    # 创建虚拟数据
    print("\nCreating dummy data...")
    X_train, y_train = create_dummy_data(200, input_shape)
    X_val, y_val = create_dummy_data(40, input_shape)
    
    # 创建数据集
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_dataset = train_dataset.shuffle(buffer_size=100).batch(batch_size)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_dataset = val_dataset.batch(batch_size)
    
    # 训练模型
    print("\nTraining model...")
    history = model.train(train_dataset, val_dataset, epochs=epochs)
    
    # 绘制训练历史
    print("\nPlotting training history...")
    model.plot_training_history('tensorflow_training_history.png')
    
    # 评估模型
    print("\nEvaluating model...")
    test_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    test_dataset = test_dataset.batch(batch_size)
    results = model.evaluate(test_dataset)
    
    # 绘制ROC曲线
    model.plot_roc_curve(results['labels'], results['predictions'], 'tensorflow_roc_curve.png')
    
    # 保存模型
    model.save_model('tensorflow_luna_model.keras')
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
