"""
使用PyTorch搭建LUNA16肺结节检测模型
包含3D CNN、U-Net、ResNet等架构
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import pandas as pd
from datetime import datetime
from tqdm import tqdm


# 设置随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class Conv3DBlock(nn.Module):
    """
    3D卷积块
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Conv3DBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class PyTorch3DCNN(nn.Module):
    """
    PyTorch 3D CNN分类模型
    """
    def __init__(self, in_channels=1, num_classes=1):
        super(PyTorch3DCNN, self).__init__()
        
        # 卷积块1
        self.conv1_1 = Conv3DBlock(in_channels, 32)
        self.conv1_2 = Conv3DBlock(32, 32)
        self.pool1 = nn.MaxPool3d(2)
        self.dropout1 = nn.Dropout3d(0.25)
        
        # 卷积块2
        self.conv2_1 = Conv3DBlock(32, 64)
        self.conv2_2 = Conv3DBlock(64, 64)
        self.pool2 = nn.MaxPool3d(2)
        self.dropout2 = nn.Dropout3d(0.25)
        
        # 卷积块3
        self.conv3_1 = Conv3DBlock(64, 128)
        self.conv3_2 = Conv3DBlock(128, 128)
        self.pool3 = nn.MaxPool3d(2)
        self.dropout3 = nn.Dropout3d(0.25)
        
        # 卷积块4
        self.conv4_1 = Conv3DBlock(128, 256)
        self.conv4_2 = Conv3DBlock(256, 256)
        self.pool4 = nn.MaxPool3d(2)
        self.dropout4 = nn.Dropout3d(0.25)
        
        # 全连接层
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256 * 4 * 4 * 4, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.relu_fc1 = nn.ReLU(inplace=True)
        self.dropout_fc1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.relu_fc2 = nn.ReLU(inplace=True)
        self.dropout_fc2 = nn.Dropout(0.5)
        
        # 输出层
        if num_classes == 1:
            self.output = nn.Linear(256, 1)
            self.sigmoid = nn.Sigmoid()
        else:
            self.output = nn.Linear(256, num_classes)
            self.softmax = nn.Softmax(dim=1)
        
        self.num_classes = num_classes
    
    def forward(self, x):
        # 卷积块1
        x = self.conv1_1(x)
        x = self.conv1_2(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # 卷积块2
        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # 卷积块3
        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # 卷积块4
        x = self.conv4_1(x)
        x = self.conv4_2(x)
        x = self.pool4(x)
        x = self.dropout4(x)
        
        # 全连接层
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = self.relu_fc1(x)
        x = self.dropout_fc1(x)
        
        x = self.fc2(x)
        x = self.bn_fc2(x)
        x = self.relu_fc2(x)
        x = self.dropout_fc2(x)
        
        # 输出
        x = self.output(x)
        if self.num_classes == 1:
            x = self.sigmoid(x)
        else:
            x = self.softmax(x)
        
        return x


class PyTorch3DUNet(nn.Module):
    """
    PyTorch 3D U-Net分割模型
    """
    def __init__(self, in_channels=1, out_channels=1):
        super(PyTorch3DUNet, self).__init__()
        
        # 编码器
        # 第一层
        self.enc1_1 = Conv3DBlock(in_channels, 32)
        self.enc1_2 = Conv3DBlock(32, 32)
        self.pool1 = nn.MaxPool3d(2)
        
        # 第二层
        self.enc2_1 = Conv3DBlock(32, 64)
        self.enc2_2 = Conv3DBlock(64, 64)
        self.pool2 = nn.MaxPool3d(2)
        
        # 第三层
        self.enc3_1 = Conv3DBlock(64, 128)
        self.enc3_2 = Conv3DBlock(128, 128)
        self.pool3 = nn.MaxPool3d(2)
        
        # 瓶颈层
        self.bottleneck_1 = Conv3DBlock(128, 256)
        self.bottleneck_2 = Conv3DBlock(256, 256)
        
        # 解码器
        # 第三层上采样
        self.up3 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec3_1 = Conv3DBlock(256, 128)
        self.dec3_2 = Conv3DBlock(128, 128)
        
        # 第二层上采样
        self.up2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec2_1 = Conv3DBlock(128, 64)
        self.dec2_2 = Conv3DBlock(64, 64)
        
        # 第一层上采样
        self.up1 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec1_1 = Conv3DBlock(64, 32)
        self.dec1_2 = Conv3DBlock(32, 32)
        
        # 输出层
        self.output = nn.Conv3d(32, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 编码器
        c1 = self.enc1_1(x)
        c1 = self.enc1_2(c1)
        p1 = self.pool1(c1)
        
        c2 = self.enc2_1(p1)
        c2 = self.enc2_2(c2)
        p2 = self.pool2(c2)
        
        c3 = self.enc3_1(p2)
        c3 = self.enc3_2(c3)
        p3 = self.pool3(c3)
        
        # 瓶颈层
        c4 = self.bottleneck_1(p3)
        c4 = self.bottleneck_2(c4)
        
        # 解码器
        u3 = self.up3(c4)
        u3 = torch.cat([u3, c3], dim=1)
        u3 = self.dec3_1(u3)
        u3 = self.dec3_2(u3)
        
        u2 = self.up2(u3)
        u2 = torch.cat([u2, c2], dim=1)
        u2 = self.dec2_1(u2)
        u2 = self.dec2_2(u2)
        
        u1 = self.up1(u2)
        u1 = torch.cat([u1, c1], dim=1)
        u1 = self.dec1_1(u1)
        u1 = self.dec1_2(u1)
        
        # 输出
        out = self.output(u1)
        out = self.sigmoid(out)
        
        return out


class ResidualBlock3D(nn.Module):
    """
    3D残差块
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock3D, self).__init__()
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        
        # 如果输入输出维度不匹配，使用1x1卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out


class PyTorch3DResNet(nn.Module):
    """
    PyTorch 3D ResNet模型
    """
    def __init__(self, in_channels=1, num_classes=1):
        super(PyTorch3DResNet, self).__init__()
        
        # 初始卷积
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        
        # 残差块组
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # 全连接层
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.relu_fc1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.relu_fc2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.5)
        
        # 输出层
        if num_classes == 1:
            self.output = nn.Linear(256, 1)
            self.sigmoid = nn.Sigmoid()
        else:
            self.output = nn.Linear(256, num_classes)
            self.softmax = nn.Softmax(dim=1)
        
        self.num_classes = num_classes
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        layers.append(ResidualBlock3D(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock3D(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # 初始卷积
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # 残差块组
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # 全局平均池化
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # 全连接层
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = self.relu_fc1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn_fc2(x)
        x = self.relu_fc2(x)
        x = self.dropout2(x)
        
        # 输出
        x = self.output(x)
        if self.num_classes == 1:
            x = self.sigmoid(x)
        else:
            x = self.softmax(x)
        
        return x


class PyTorchLUNAModel:
    """
    PyTorch LUNA16模型训练器
    """
    
    def __init__(self, model_type='cnn', input_shape=(1, 64, 64, 64), num_classes=1, device=None):
        """
        初始化训练器
        
        Args:
            model_type: 模型类型 ('cnn', 'unet', 'resnet')
            input_shape: 输入形状
            num_classes: 类别数
            device: 计算设备
        """
        self.model_type = model_type
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 构建模型
        self.model = self._build_model()
        self.model.to(self.device)
        
        # 优化器和损失函数
        self.optimizer = None
        self.criterion = None
        self.scheduler = None
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'train_auc': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_auc': []
        }
        
        # TensorBoard
        self.writer = None
    
    def _build_model(self):
        """
        构建模型
        """
        in_channels = self.input_shape[0]
        
        if self.model_type == 'cnn':
            return PyTorch3DCNN(in_channels=in_channels, num_classes=self.num_classes)
        elif self.model_type == 'unet':
            return PyTorch3DUNet(in_channels=in_channels, out_channels=1)
        elif self.model_type == 'resnet':
            return PyTorch3DResNet(in_channels=in_channels, num_classes=self.num_classes)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def compile(self, learning_rate=0.001, weight_decay=1e-5):
        """
        编译模型
        
        Args:
            learning_rate: 学习率
            weight_decay: 权重衰减
        """
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        if self.num_classes == 1:
            self.criterion = nn.BCELoss()
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        print(f"Model compiled successfully!")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train_epoch(self, train_loader):
        """
        训练一个epoch
        
        Args:
            train_loader: 训练数据加载器
            
        Returns:
            epoch_loss: 平均损失
            epoch_acc: 平均准确率
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc='Training')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            output = self.model(data)
            
            # 计算损失
            if self.num_classes == 1:
                loss = self.criterion(output.squeeze(), target.float())
                pred = (output.squeeze() > 0.5).float()
            else:
                loss = self.criterion(output, target.long())
                pred = output.argmax(dim=1)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 统计
            running_loss += loss.item()
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
            all_preds.extend(output.squeeze().detach().cpu().numpy())
            all_labels.extend(target.cpu().numpy())
            
            # 更新进度条
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total
        epoch_auc = roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5
        
        return epoch_loss, epoch_acc, epoch_auc
    
    def validate(self, val_loader):
        """
        验证模型
        
        Args:
            val_loader: 验证数据加载器
            
        Returns:
            val_loss: 平均损失
            val_acc: 平均准确率
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in tqdm(val_loader, desc='Validation'):
                data, target = data.to(self.device), target.to(self.device)
                
                # 前向传播
                output = self.model(data)
                
                # 计算损失
                if self.num_classes == 1:
                    loss = self.criterion(output.squeeze(), target.float())
                    pred = (output.squeeze() > 0.5).float()
                else:
                    loss = self.criterion(output, target.long())
                    pred = output.argmax(dim=1)
                
                # 统计
                running_loss += loss.item()
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
                all_preds.extend(output.squeeze().cpu().numpy())
                all_labels.extend(target.cpu().numpy())
        
        val_loss = running_loss / len(val_loader)
        val_acc = correct / total
        val_auc = roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5
        
        return val_loss, val_acc, val_auc
    
    def train(self, train_loader, val_loader, epochs=100, log_dir='runs'):
        """
        训练模型
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            log_dir: TensorBoard日志目录
            
        Returns:
            history: 训练历史
        """
        # TensorBoard
        self.writer = SummaryWriter(log_dir)
        
        best_val_auc = 0.0
        patience_counter = 0
        patience = 10
        
        print(f"\nStarting training for {epochs} epochs...")
        print("=" * 60)
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 40)
            
            # 训练
            train_loss, train_acc, train_auc = self.train_epoch(train_loader)
            
            # 验证
            val_loss, val_acc, val_auc = self.validate(val_loader)
            
            # 学习率调整
            self.scheduler.step(val_loss)
            
            # 保存历史
            self.history['train_loss'].append(train_loss)
            self.history['train_accuracy'].append(train_acc)
            self.history['train_auc'].append(train_auc)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_acc)
            self.history['val_auc'].append(val_auc)
            
            # TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            self.writer.add_scalar('AUC/train', train_auc, epoch)
            self.writer.add_scalar('AUC/val', val_auc, epoch)
            
            # 打印结果
            print(f"\nEpoch {epoch + 1} Results:")
            print(f"Train - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}, AUC: {train_auc:.4f}")
            print(f"Val   - Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, AUC: {val_auc:.4f}")
            
            # 保存最佳模型
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                self.save_model('best_model.pth')
                print(f"New best model saved with AUC: {val_auc:.4f}")
            else:
                patience_counter += 1
            
            # 早停
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
        
        self.writer.close()
        
        print("\n" + "=" * 60)
        print("Training completed!")
        print("=" * 60)
        
        return self.history
    
    def evaluate(self, test_loader):
        """
        评估模型
        
        Args:
            test_loader: 测试数据加载器
            
        Returns:
            results: 评估结果字典
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Testing'):
                data = data.to(self.device)
                output = self.model(data)
                
                all_preds.extend(output.squeeze().cpu().numpy())
                all_labels.extend(target.numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # 计算指标
        pred_labels = (all_preds > 0.5).astype(int)
        accuracy = np.mean(pred_labels == all_labels)
        auc = roc_auc_score(all_labels, all_preds)
        
        results = {
            'accuracy': accuracy,
            'auc': auc,
            'predictions': all_preds,
            'labels': all_labels
        }
        
        print("\nTest Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC: {auc:.4f}")
        
        return results
    
    def predict(self, X):
        """
        预测
        
        Args:
            X: 输入数据 (numpy数组)
            
        Returns:
            predictions: 预测结果
        """
        self.model.eval()
        
        if not isinstance(X, torch.Tensor):
            X = torch.FloatTensor(X)
        
        X = X.to(self.device)
        
        with torch.no_grad():
            output = self.model(X)
        
        return output.cpu().numpy()
    
    def save_model(self, filepath):
        """
        保存模型
        
        Args:
            filepath: 保存路径
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        加载模型
        
        Args:
            filepath: 模型路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if self.optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'history' in checkpoint:
            self.history = checkpoint['history']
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


def create_dummy_data(num_samples=1000, input_shape=(1, 64, 64, 64)):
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
    主函数，演示PyTorch模型构建和训练
    """
    print("=" * 60)
    print("PyTorch LUNA16 Model Training Demo")
    print("=" * 60)
    
    # 设置随机种子
    set_seed(42)
    
    # 设置参数
    input_shape = (1, 64, 64, 64)  # PyTorch格式: (C, D, H, W)
    batch_size = 4
    epochs = 10
    
    # 创建模型
    print("\nBuilding 3D CNN model...")
    model = PyTorchLUNAModel(model_type='cnn', input_shape=input_shape)
    model.compile(learning_rate=0.001)
    
    # 创建虚拟数据
    print("\nCreating dummy data...")
    X_train, y_train = create_dummy_data(200, input_shape)
    X_val, y_val = create_dummy_data(40, input_shape)
    
    # 创建数据加载器
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 训练模型
    print("\nTraining model...")
    history = model.train(train_loader, val_loader, epochs=epochs)
    
    # 绘制训练历史
    print("\nPlotting training history...")
    model.plot_training_history('pytorch_training_history.png')
    
    # 评估模型
    print("\nEvaluating model...")
    test_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    results = model.evaluate(test_loader)
    
    # 绘制ROC曲线
    model.plot_roc_curve(results['labels'], results['predictions'], 'pytorch_roc_curve.png')
    
    # 保存模型
    model.save_model('pytorch_luna_model.pth')
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
