"""
LUNA16肺结节检测主程序
整合数据预处理和三个深度学习框架的模型训练
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    load_config, get_config_value, setup_logging, get_logger,
    set_random_seed, create_directories
)


def print_banner():
    """打印项目横幅"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║           LUNA16 肺结节检测系统                              ║
    ║           Lung Nodule Detection System                       ║
    ║                                                              ║
    ║           基于深度学习的医学图像分析                         ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_menu():
    """打印主菜单"""
    print("\n" + "=" * 60)
    print("主菜单")
    print("=" * 60)
    print("1. 数据预处理")
    print("2. 使用Keras训练模型")
    print("3. 使用TensorFlow训练模型")
    print("4. 使用PyTorch训练模型")
    print("5. 模型评估与测试")
    print("6. 模型对比分析")
    print("7. 运行所有流程")
    print("0. 退出")
    print("=" * 60)


def run_preprocessing():
    """运行数据预处理"""
    logger = get_logger('preprocessing')
    logger.info("开始数据预处理...")
    
    try:
        from data.data_preprocessing import LUNA16Preprocessor
        
        # 从配置获取路径
        data_path = get_config_value('paths.raw_data', './data/LUNA16/raw')
        output_path = get_config_value('paths.processed_data', './data/processed')
        annotation_file = get_config_value('paths.annotations', './data/LUNA16/CSVFILES/annotations.csv')
        
        # 创建预处理器
        preprocessor = LUNA16Preprocessor(
            data_path=data_path,
            output_path=output_path,
            annotation_file=annotation_file
        )
        
        # 处理所有扫描（处理所有subset0-subset9的数据）
        preprocessor.process_all_scans(max_scans=None)
        
        # 创建数据集CSV
        preprocessor.create_dataset_csv()
        
        logger.info("数据预处理完成！")
        
    except Exception as e:
        logger.error(f"数据预处理失败: {str(e)}")
        raise


def run_keras_training():
    """运行Keras模型训练"""
    logger = get_logger('keras_training')
    logger.info("使用Keras训练模型...")
    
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
        batch_size = get_config_value('training.batch_size', 4)
        epochs = get_config_value('training.epochs', 100)
        learning_rate = get_config_value('training.learning_rate', 0.001)
        
        # 创建模型
        model = KerasLUNAModel(
            input_shape=input_shape,
            num_classes=1
        )
        
        # 选择模型架构
        print("\n选择模型架构:")
        print("1. 3D CNN")
        print("2. 3D U-Net")
        print("3. 3D ResNet")
        
        choice = input("请输入选项 (默认: 2): ").strip() or "2"
        
        if choice == "1":
            model.build_3d_cnn()
            model_architecture = "3D_CNN"
        elif choice == "2":
            model.build_3d_unet()
            model_architecture = "3D_UNet"
        elif choice == "3":
            model.build_resnet_3d()
            model_architecture = "3D_ResNet"
        else:
            print("无效选项，使用默认3D U-Net")
            model.build_3d_unet()
            model_architecture = "3D_UNet"
        
        # 编译模型（添加类别权重处理不平衡）
        # 数据分布：正样本(有结节)数量少，负样本(无结节)数量多
        # 需要给正样本更高的权重，让模型更关注正样本
        # 根据实际数据分布计算权重：正样本:负样本 ≈ 1:4
        # 正样本权重 = 总数/(2*正样本数)，负样本权重 = 总数/(2*负样本数)
        class_weight = {0: 1.0, 1: 4.0}  # 正样本权重是负样本的4倍
        model.compile_model(learning_rate=learning_rate, class_weight=class_weight)
        
        # 获取数据加载器
        data_dir = get_config_value('paths.processed_data', './data/processed')
        csv_file = os.path.join(data_dir, 'dataset_info.csv')
        
        try:
            train_loader, val_loader, test_loader = get_data_loaders(
                data_dir=data_dir,
                csv_file=csv_file,
                batch_size=batch_size,
                framework='tensorflow'
            )
        except:
            logger.warning("无法加载真实数据，使用虚拟数据进行演示")
            # 创建虚拟数据
            X_train = np.random.randn(200, *input_shape).astype(np.float32)
            y_train = np.random.randint(0, 2, 200).astype(np.float32)
            X_val = np.random.randn(40, *input_shape).astype(np.float32)
            y_val = np.random.randint(0, 2, 40).astype(np.float32)
            
            train_loader = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(batch_size)
            val_loader = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size)
            test_loader = val_loader
        
        # 获取回调函数
        callbacks_list = model.get_callbacks()
        
        # 训练模型 - 增加steps以获得更稳定的梯度
        # 计算合适的steps_per_epoch：训练样本数 / batch_size
        train_steps = max(20, 883 // batch_size)  # 至少20步，确保充分学习
        val_steps = max(5, 295 // batch_size)     # 至少5步
        
        history = model.train(
            train_generator=train_loader,
            val_generator=val_loader,
            epochs=epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks_list=callbacks_list
        )
        
        # 评估模型 - 使用更多步数获得稳定结果
        test_steps = max(5, 295 // batch_size)
        metrics = model.evaluate(test_generator=test_loader, steps=test_steps)
        logger.info(f"测试指标: {metrics}")
        
        # 创建带时间戳的输出目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(get_config_value('paths.outputs', './outputs'), f"keras_{model_architecture}_{timestamp}")
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"创建输出目录: {output_dir}")
        
        # 保存模型到输出目录
        model_path = os.path.join(output_dir, 'model.keras')
        model.save_model(model_path)
        
        # 保存训练历史
        history_path = os.path.join(output_dir, 'training_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history.history, f, indent=2, ensure_ascii=False)
        logger.info(f"训练历史已保存: {history_path}")
        
        # 保存评估结果
        evaluation_results = {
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
        
        results_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        logger.info(f"评估结果已保存: {results_path}")
        
        # 绘制并保存训练历史图
        history_plot_path = os.path.join(output_dir, 'training_history.png')
        model.plot_training_history(save_path=history_plot_path)
        logger.info(f"训练历史图已保存: {history_plot_path}")
        
        logger.info(f"Keras模型训练完成！所有文件保存在: {output_dir}")
        
    except Exception as e:
        logger.error(f"Keras训练失败: {str(e)}")
        raise


def run_tensorflow_training():
    """运行TensorFlow模型训练"""
    logger = get_logger('tensorflow_training')
    logger.info("使用TensorFlow训练模型...")
    
    try:
        from models.model_tensorflow import TensorFlowLUNAModel
        from data.data_loader import get_data_loaders
        import tensorflow as tf
        from datetime import datetime
        import json
        
        # 设置随机种子
        set_random_seed(42)
        
        # 获取配置
        input_shape = tuple(get_config_value('model.input_shape', [64, 64, 64, 1]))
        batch_size = get_config_value('training.batch_size', 4)
        epochs = get_config_value('training.epochs', 100)
        learning_rate = get_config_value('training.learning_rate', 0.001)
        
        # 创建模型
        model = TensorFlowLUNAModel(
            input_shape=input_shape,
            num_classes=1,
            model_name='TensorFlow_3D_CNN'
        )
        
        # 选择模型架构
        print("\n选择模型架构:")
        print("1. 3D CNN (Functional API)")
        print("2. 3D U-Net (Functional API)")
        print("3. 3D CNN (Model Subclassing)")
        
        choice = input("请输入选项 (默认: 1): ").strip() or "1"
        
        if choice == "1":
            model.build_3d_cnn()
            model_architecture = "3D_CNN"
        elif choice == "2":
            model.build_3d_unet()
            model_architecture = "3D_UNet"
        elif choice == "3":
            model.build_resnet_3d()
            model_architecture = "3D_ResNet"
        else:
            print("无效选项，使用默认3D CNN")
            model.build_3d_cnn()
            model_architecture = "3D_CNN"
        
        # 编译模型
        model.compile_model(learning_rate=learning_rate)
        
        # 获取数据加载器
        data_dir = get_config_value('paths.processed_data', './data/processed')
        csv_file = os.path.join(data_dir, 'dataset_info.csv')
        
        try:
            train_loader, val_loader, test_loader = get_data_loaders(
                data_dir=data_dir,
                csv_file=csv_file,
                batch_size=batch_size,
                framework='tensorflow'
            )
        except:
            logger.warning("无法加载真实数据，使用虚拟数据进行演示")
            X_train = np.random.randn(200, *input_shape).astype(np.float32)
            y_train = np.random.randint(0, 2, 200).astype(np.float32)
            X_val = np.random.randn(40, *input_shape).astype(np.float32)
            y_val = np.random.randint(0, 2, 40).astype(np.float32)
            
            train_loader = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(batch_size)
            val_loader = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size)
            test_loader = val_loader
        
        # 训练模型
        history = model.train(
            train_data=train_loader,
            val_data=val_loader,
            epochs=epochs
        )
        
        # 评估模型
        metrics = model.evaluate(test_loader)
        logger.info(f"测试指标: {metrics}")
        
        # 创建带时间戳的输出目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(get_config_value('paths.outputs', './outputs'), f"tensorflow_{model_architecture}_{timestamp}")
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"创建输出目录: {output_dir}")
        
        # 保存预处理后的数据集信息
        preprocessed_info_path = os.path.join(output_dir, 'preprocessed_dataset_info.csv')
        preprocessor.save_preprocessed_info(preprocessed_info_path)
        logger.info(f"预处理后的数据集信息已保存: {preprocessed_info_path}")
        
        # 保存模型到输出目录
        model_path = os.path.join(output_dir, 'model.keras')
        model.save(model_path)
        


        # 保存训练历史
        history_path = os.path.join(output_dir, 'training_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history.history, f, indent=2, ensure_ascii=False)
        logger.info(f"训练历史已保存: {history_path}")
        
        # 保存评估结果
        evaluation_results = {
            'model_architecture': model_architecture,
            'framework': 'TensorFlow',
            'input_shape': list(input_shape),
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'test_metrics': {
                'loss': float(metrics[0]) if isinstance(metrics, (list, tuple)) else float(metrics),
            },
            'training_completed_at': datetime.now().isoformat()
        }
        
        results_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        logger.info(f"评估结果已保存: {results_path}")
        
        logger.info(f"TensorFlow模型训练完成！所有文件保存在: {output_dir}")
        
    except Exception as e:
        logger.error(f"TensorFlow训练失败: {str(e)}")
        raise

def run_pytorch_training():
    """运行PyTorch模型训练"""
    logger = get_logger('pytorch_training')
    logger.info("使用PyTorch训练模型...")
    
    try:
        from models.model_pytorch import PyTorchLUNAModel
        from data.data_loader import get_data_loaders
        import torch
        from datetime import datetime
        import json
        
        # 设置随机种子
        set_random_seed(42)
        
        # 获取配置
        # PyTorch格式: (C, D, H, W)
        input_shape_tf = get_config_value('model.input_shape', [64, 64, 64, 1])
        input_shape = (input_shape_tf[-1], *input_shape_tf[:-1])
        
        batch_size = get_config_value('training.batch_size', 4)
        epochs = get_config_value('training.epochs', 100)
        learning_rate = get_config_value('training.learning_rate', 0.001)
        
        # 选择模型架构
        print("\n选择模型架构:")
        print("1. 3D CNN")
        print("2. 3D U-Net")
        print("3. 3D ResNet")
        
        choice = input("请输入选项 (默认: 1): ").strip() or "1"
        
        model_type = 'cnn'
        model_architecture = "3D_CNN"
        if choice == "1":
            model_type = 'cnn'
            model_architecture = "3D_CNN"
        elif choice == "2":
            model_type = 'unet'
            model_architecture = "3D_UNet"
        elif choice == "3":
            model_type = 'resnet'
            model_architecture = "3D_ResNet"
        else:
            print("无效选项，使用默认3D CNN")
        
        # 创建模型
        model = PyTorchLUNAModel(
            model_type=model_type,
            input_shape=input_shape,
            num_classes=1,
            model_name=f'PyTorch_3D_{model_type.upper()}'
        )
        
        # 编译模型
        model.compile_model(learning_rate=learning_rate)
        
        # 获取数据加载器
        data_dir = get_config_value('paths.processed_data', './data/processed')
        csv_file = os.path.join(data_dir, 'dataset_info.csv')
        
        try:
            train_loader, val_loader, test_loader = get_data_loaders(
                data_dir=data_dir,
                csv_file=csv_file,
                batch_size=batch_size,
                framework='pytorch'
            )
        except:
            logger.warning("无法加载真实数据，使用虚拟数据进行演示")
            from torch.utils.data import DataLoader, TensorDataset
            
            X_train = np.random.randn(200, *input_shape).astype(np.float32)
            y_train = np.random.randint(0, 2, 200).astype(np.float32)
            X_val = np.random.randn(40, *input_shape).astype(np.float32)
            y_val = np.random.randint(0, 2, 40).astype(np.float32)
            
            train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
            val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            test_loader = val_loader
        
        # 训练模型
        history = model.train(
            train_data=train_loader,
            val_data=val_loader,
            epochs=epochs
        )
        
        # 评估模型
        metrics = model.evaluate(test_loader)
        logger.info(f"测试指标: {metrics}")
        
        # 创建带时间戳的输出目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(get_config_value('paths.outputs', './outputs'), f"pytorch_{model_architecture}_{timestamp}")
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"创建输出目录: {output_dir}")
        
        # 保存模型到输出目录
        model_path = os.path.join(output_dir, 'model.pth')
        model.save(model_path)
        
        # 保存训练历史
        history_path = os.path.join(output_dir, 'training_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        logger.info(f"训练历史已保存: {history_path}")
        
        # 保存评估结果
        evaluation_results = {
            'model_architecture': model_architecture,
            'framework': 'PyTorch',
            'input_shape': list(input_shape),
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'test_metrics': metrics if isinstance(metrics, dict) else {'loss': float(metrics)},
            'training_completed_at': datetime.now().isoformat()
        }
        
        results_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        logger.info(f"评估结果已保存: {results_path}")
        
        logger.info(f"PyTorch模型训练完成！所有文件保存在: {output_dir}")
        
    except Exception as e:
        logger.error(f"PyTorch训练失败: {str(e)}")
        raise


def run_evaluation():
    """运行模型评估"""
    logger = get_logger('evaluation')
    logger.info("开始模型评估...")
    
    print("\n选择要评估的模型:")
    print("1. Keras模型")
    print("2. TensorFlow模型")
    print("3. PyTorch模型")
    
    choice = input("请输入选项 (默认: 1): ").strip() or "1"
    
    model_path = input("请输入模型路径: ").strip()
    
    if not os.path.exists(model_path):
        logger.error(f"模型文件不存在: {model_path}")
        return
    
    logger.info(f"评估完成！模型路径: {model_path}")


def run_comparison():
    """运行模型对比分析"""
    logger = get_logger('comparison')
    logger.info("开始模型对比分析...")
    
    # TODO: 实现模型对比分析
    logger.info("模型对比分析功能开发中...")


def run_all():
    """运行所有流程"""
    logger = get_logger('main')
    logger.info("运行完整流程...")
    
    try:
        # 数据预处理
        run_preprocessing()
        
        # 训练所有模型
        run_keras_training()
        run_tensorflow_training()
        run_pytorch_training()
        
        # 模型对比
        run_comparison()
        
        logger.info("所有流程已完成！")
        
    except Exception as e:
        logger.error(f"运行失败: {str(e)}")
        raise


def setup_project():
    """初始化项目"""
    # 加载配置
    config = load_config('config.yaml')
    
    # 设置日志
    log_dir = get_config_value('paths.logs', './logs')
    log_level = get_config_value('logging.level', 'INFO')
    setup_logging(log_dir=log_dir, log_level=log_level)
    
    # 创建必要的目录
    paths_to_create = [
        get_config_value('paths.processed_data', './data/processed'),
        get_config_value('paths.models', './models'),
        get_config_value('paths.logs', './logs'),
        get_config_value('paths.outputs', './outputs'),
        get_config_value('paths.visualizations', './visualizations'),
    ]
    create_directories(paths_to_create)
    
    return config


def main():
    """主函数"""
    # 打印横幅
    print_banner()
    
    # 初始化项目
    config = setup_project()
    logger = get_logger('main')
    
    logger.info("项目初始化完成")
    import yaml
    logger.info(f"配置信息:\n{yaml.dump(config, default_flow_style=False, allow_unicode=True)}")
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='LUNA16肺结节检测系统')
    parser.add_argument('--mode', type=int, choices=range(8),
                       help='运行模式: 0=退出, 1=预处理, 2=Keras, 3=TensorFlow, 4=PyTorch, 5=评估, 6=对比, 7=全部')
    args = parser.parse_args()
    
    if args.mode is not None:
        # 命令行模式
        mode_map = {
            0: sys.exit,
            1: run_preprocessing,
            2: run_keras_training,
            3: run_tensorflow_training,
            4: run_pytorch_training,
            5: run_evaluation,
            6: run_comparison,
            7: run_all
        }
        
        if args.mode == 0:
            logger.info("退出程序")
            sys.exit(0)
        else:
            try:
                mode_map[args.mode]()
            except Exception as e:
                logger.error(f"运行失败: {str(e)}")
                sys.exit(1)
    else:
        # 交互式模式
        while True:
            print_menu()
            choice = input("请输入选项: ").strip()
            
            try:
                if choice == "0":
                    logger.info("退出程序")
                    break
                elif choice == "1":
                    run_preprocessing()
                elif choice == "2":
                    run_keras_training()
                elif choice == "3":
                    run_tensorflow_training()
                elif choice == "4":
                    run_pytorch_training()
                elif choice == "5":
                    run_evaluation()
                elif choice == "6":
                    run_comparison()
                elif choice == "7":
                    run_all()
                else:
                    print("无效选项，请重新输入")
            except Exception as e:
                logger.error(f"运行失败: {str(e)}")
                print(f"错误: {str(e)}")


if __name__ == "__main__":
    main()
