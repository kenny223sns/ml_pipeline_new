#!/usr/bin/env python3
"""
完整機器學習流程執行腳本

這個腳本執行從 Sionna GT 生成到模型評估的完整流程。

使用方式:
    python run_full_pipeline.py --scene_dir /path/to/scene --config_type ocean_4096
"""

import argparse
import logging
import sys
from pathlib import Path
import time
import traceback

# 添加模組路徑
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent))

from modules import SionnaGTGenerator, DataProcessor, UNetTrainer, ModelEvaluator
from examples.config_example import create_config, create_ocean_config, create_urban_config


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """設置日誌"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('ml_pipeline.log')
        ]
    )
    return logging.getLogger(__name__)


def validate_scene_dir(scene_dir: Path) -> bool:
    """驗證場景目錄"""
    required_files = ["scene.xml", "2D_Building_Height_Map.npy"]
    
    for file_name in required_files:
        if not (scene_dir / file_name).exists():
            logging.error(f"缺少必需文件: {file_name}")
            return False
    
    return True


def run_sionna_gt_generation(config: dict, logger: logging.Logger) -> bool:
    """執行 Sionna GT 生成"""
    try:
        logger.info("=== 步驟 1: Sionna GT 生成 ===")
        
        gt_generator = SionnaGTGenerator(config['scene_dir'], config['sionna'])
        gt_results = gt_generator.generate_and_save_gt()
        
        logger.info("Sionna GT 生成完成")
        return True
        
    except Exception as e:
        logger.error(f"Sionna GT 生成失敗: {e}")
        logger.error(traceback.format_exc())
        return False


def run_data_processing(config: dict, logger: logging.Logger) -> dict:
    """執行資料預處理"""
    try:
        logger.info("=== 步驟 2: 資料預處理 ===")
        
        data_config = {**config['data_processing'], 
                      'tile_size': config['tile_size'],
                      'resolution': config['resolution']}
        
        processor = DataProcessor(config['scene_dir'], data_config)
        data_dict = processor.process_all_data()
        
        # 可視化數據
        if config['evaluation']['save_visualizations']:
            viz_path = Path(config['scene_dir']) / "data_visualization.png"
            processor.visualize_data(data_dict, str(viz_path))
        
        logger.info("資料預處理完成")
        return data_dict
        
    except Exception as e:
        logger.error(f"資料預處理失敗: {e}")
        logger.error(traceback.format_exc())
        return None


def run_model_training(config: dict, data_dict: dict, logger: logging.Logger) -> dict:
    """執行模型訓練"""
    try:
        logger.info("=== 步驟 3: 模型訓練 ===")
        
        trainer = UNetTrainer(config['scene_dir'], config['training'])
        training_results = trainer.train_full_pipeline(data_dict)
        
        logger.info("模型訓練完成")
        return training_results
        
    except Exception as e:
        logger.error(f"模型訓練失敗: {e}")
        logger.error(traceback.format_exc())
        return None


def run_evaluation(config: dict, training_results: dict, data_dict: dict, 
                  logger: logging.Logger) -> dict:
    """執行模型評估"""
    try:
        logger.info("=== 步驟 4: 模型評估 ===")
        
        evaluator = ModelEvaluator(config['scene_dir'], config['evaluation'])
        evaluation_results = evaluator.evaluate_full_pipeline(training_results, data_dict)
        
        logger.info("模型評估完成")
        return evaluation_results
        
    except Exception as e:
        logger.error(f"模型評估失敗: {e}")
        logger.error(traceback.format_exc())
        return None


def main():
    """主函數"""
    parser = argparse.ArgumentParser(description='執行完整的機器學習流程')
    
    parser.add_argument('--scene_dir', type=str, required=True,
                       help='場景目錄路徑')
    parser.add_argument('--config_type', type=str, default='ocean_4096',
                       choices=['ocean_4096', 'urban_512', 'custom'],
                       help='配置類型')
    parser.add_argument('--tile_size', type=int, default=4096,
                       help='場景大小（僅 custom 類型使用）')
    parser.add_argument('--resolution', type=int, default=128,
                       help='解析度（僅 custom 類型使用）')
    parser.add_argument('--skip_gt', action='store_true',
                       help='跳過 Ground Truth 生成（如果已存在）')
    parser.add_argument('--skip_data', action='store_true',
                       help='跳過資料預處理（如果已存在）')
    parser.add_argument('--skip_training', action='store_true',
                       help='跳過模型訓練（如果已存在）')
    parser.add_argument('--log_level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='日誌級別')
    
    args = parser.parse_args()
    
    # 設置日誌
    logger = setup_logging(args.log_level)
    
    # 驗證場景目錄
    scene_dir = Path(args.scene_dir)
    if not scene_dir.exists():
        logger.error(f"場景目錄不存在: {scene_dir}")
        return 1
    
    if not validate_scene_dir(scene_dir):
        logger.error("場景目錄驗證失敗")
        return 1
    
    # 創建配置
    if args.config_type == 'ocean_4096':
        config = create_ocean_config(str(scene_dir))
    elif args.config_type == 'urban_512':
        config = create_urban_config(str(scene_dir))
    else:  # custom
        config = create_config(str(scene_dir), args.tile_size, args.resolution)
    
    logger.info(f"開始執行機器學習流程")
    logger.info(f"場景目錄: {scene_dir}")
    logger.info(f"配置類型: {args.config_type}")
    logger.info(f"瓦片大小: {config['tile_size']}m")
    logger.info(f"解析度: {config['resolution']}px")
    
    start_time = time.time()
    
    try:
        # 步驟 1: Sionna GT 生成
        if not args.skip_gt and config['pipeline']['generate_gt']:
            if not (scene_dir / "S_full.npy").exists():
                if not run_sionna_gt_generation(config, logger):
                    return 1
            else:
                logger.info("Ground Truth 已存在，跳過生成")
        
        # 步驟 2: 資料預處理
        if not args.skip_data and config['pipeline']['process_data']:
            if not (scene_dir / "inputs_1st.npy").exists():
                data_dict = run_data_processing(config, logger)
                if data_dict is None:
                    return 1
            else:
                logger.info("預處理數據已存在，載入現有數據")
                import numpy as np
                data_dict = {
                    'inputs_1st': np.load(scene_dir / "inputs_1st.npy"),
                    'target_1st': np.load(scene_dir / "target_1st.npy"),
                    'inputs_2nd_base': np.load(scene_dir / "inputs_2nd_base.npy"),
                    'ground_truth': np.load(scene_dir / "S_full.npy"),
                    'sparse_measurements': np.load(scene_dir / "S_sparse.npy"),
                    'measurement_mask': np.load(scene_dir / "M_mask.npy")
                }
        
        # 步驟 3: 模型訓練
        if not args.skip_training and config['pipeline']['train_models']:
            if not (scene_dir / "1st_unet_weights.pth").exists():
                training_results = run_model_training(config, data_dict, logger)
                if training_results is None:
                    return 1
            else:
                logger.info("訓練模型已存在，載入預測結果")
                import numpy as np
                training_results = {
                    'first_unet': {
                        'prediction': np.load(scene_dir / "S1_pred.npy"),
                        'final_rmse': 0.0  # 佔位符
                    },
                    'second_unet': {
                        'prediction': np.load(scene_dir / "S2_pred.npy"),
                        'final_rmse': 0.0  # 佔位符
                    }
                }
        
        # 步驟 4: 模型評估
        if config['pipeline']['evaluate_results']:
            evaluation_results = run_evaluation(config, training_results, data_dict, logger)
            if evaluation_results is None:
                return 1
        
        # 計算總時間
        total_time = time.time() - start_time
        logger.info(f"流程執行完成！總耗時: {total_time/60:.1f} 分鐘")
        
        # 輸出最終結果摘要
        if 'training_results' in locals():
            logger.info("=== 最終結果摘要 ===")
            logger.info(f"1st U-Net RMSE: {training_results['first_unet']['final_rmse']:.3f} dB")
            logger.info(f"2nd U-Net RMSE: {training_results['second_unet']['final_rmse']:.3f} dB")
            
        logger.info(f"所有輸出文件保存在: {scene_dir}")
        
        return 0
        
    except Exception as e:
        logger.error(f"流程執行失敗: {e}")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())