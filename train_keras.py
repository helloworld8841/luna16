"""
Keras模型训练脚本（非交互式）
直接使用3D U-Net训练20轮
"""

import os
import sys
import numpy as np
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    load_config, get_config_value, setup_logging, get_logger,
    set_random_seed, create_directories
)


def main():
    # 设置日志
    setup_logging()
    logger = get_logger('keras_training')
    
    logger.info("使用Keras训练3D U-Net模型（20轮）...")
    
    try:
        from models.model_keras import KerasLUNAModel
        from data.data_loader import get_data_loaders
        import tensorflow as tf
        from datetime import datetime
        import json
        
        # 设置随机种子
        set_random_seed(42)
        
        # 获取配置
        input_shape = tuple(get_config_value('model.input_shape', [64, 64, 64, 1]))
        batch_size = get_config_value('training.batch_size', 16)
        epochs = get_config_value('training.epochs', 20)
        learning_rate = get_config_value('training.learning_rate', 0.0001)
        
        logger.info(f"训练配置: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}")
        
        # 创建模型
        model = KerasLUNAModel(
            input_shape=input_shape,
            num_classes=1
        )
        
        # 使用3D U-Net架构
        logger.info("构建3D U-Net模型...")
        model.build_3d_unet()
        model_architecture = "3D_UNet"
        
        # 编译模型（使用类别权重处理不平衡）
        # 正样本权重更高，因为正样本是少数类
        class_weight = {0: 1.0, 1: 4.0}
        model.compile_model(learning_rate=learning_rate, class_weight=class_weight)
        
        # 获取数据加载器
        data_dir = get_config_value('paths.processed_data', './data/processed')
        csv_file = os.path.join(data_dir, 'dataset_info.csv')
        
        logger.info(f"加载数据: {csv_file}")
        train_loader, val_loader, test_loader = get_data_loaders(
            data_dir=data_dir,
            csv_file=csv_file,
            batch_size=batch_size,
            framework='tensorflow'
        )
        
        # 获取回调函数
        callbacks_list = model.get_callbacks()
        
        # 训练模型
        logger.info("开始训练...")
        train_steps = max(20, 800 // batch_size)
        val_steps = max(5, 200 // batch_size)
        
        history = model.train(
            train_generator=train_loader,
            val_generator=val_loader,
            epochs=epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks_list=callbacks_list
        )
        
        # 评估模型
        logger.info("评估模型...")
        test_steps = max(5, 200 // batch_size)
        metrics = model.evaluate(test_generator=test_loader, steps=test_steps)
        logger.info(f"测试指标: {metrics}")
        
        # 创建带时间戳的输出目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(get_config_value('paths.outputs', './outputs'), f"keras_{model_architecture}_{timestamp}")
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"创建输出目录: {output_dir}")
        
        # 保存模型
        model_path = os.path.join(output_dir, 'model.keras')
        model.save_model(model_path)
        
        # 保存训练历史
        history_path = os.path.join(output_dir, 'training_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history.history, f, indent=2, ensure_ascii=False)
        logger.info(f"训练历史已保存: {history_path}")
        
        # 保存评估结果
        eval_results = {
            'model_architecture': model_architecture,
            'framework': 'Keras',
            'input_shape': list(input_shape),
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'test_metrics': {
                'loss': float(metrics[0]),
                'accuracy': float(metrics[1]),
                'auc': float(metrics[2])
            },
            'training_completed_at': datetime.now().isoformat()
        }
        
        eval_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(eval_path, 'w', encoding='utf-8') as f:
            json.dump(eval_results, f, indent=2, ensure_ascii=False)
        logger.info(f"评估结果已保存: {eval_path}")
        
        # 绘制训练历史
        try:
            model.plot_training_history(save_path=os.path.join(output_dir, 'training_history.png'))
            logger.info("训练历史图表已保存")
        except Exception as e:
            logger.warning(f"无法保存训练历史图表: {e}")
        
        logger.info("训练完成！")
        
    except Exception as e:
        logger.error(f"训练失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
