#!/usr/bin/env python3
"""
改進的機器學習流程執行腳本
整合所有優化以達到更好的 RMSE 性能

使用方式:
    python run_improved_pipeline.py --scene_dir /path/to/scene --config_type urban_512_improved
"""

import argparse
import logging
import sys
from pathlib import Path
import time
import traceback
import numpy as np
import json

# 添加模組路徑
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent))

from modules import SionnaGTGenerator, DataProcessor, UNetTrainer, ModelEvaluator
from examples.config_example import (
    create_improved_urban_config, 
    create_improved_ocean_config,
    create_custom_config
)


def setup_logging(log_level: str = "INFO", log_file: str = "ml_pipeline_improved.log") -> logging.Logger:
    """設置日誌"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file)
        ]
    )
    return logging.getLogger(__name__)


def validate_scene_dir(scene_dir: Path, logger: logging.Logger) -> bool:
    """驗證場景目錄"""
    required_files = ["scene.xml", "2D_Building_Height_Map.npy"]
    
    for file_name in required_files:
        if not (scene_dir / file_name).exists():
            logger.error(f"缺少必需文件: {file_name}")
            return False
    
    # 檢查建築圖大小
    building_map = np.load(scene_dir / "2D_Building_Height_Map.npy")
    logger.info(f"建築圖大小: {building_map.shape}")
    
    return True


def check_and_fix_data_compatibility(scene_dir: Path, config: dict, logger: logging.Logger):
    """檢查並修正數據兼容性問題"""
    
    # 檢查建築圖大小
    building_map_path = scene_dir / "2D_Building_Height_Map.npy"
    if building_map_path.exists():
        building_map = np.load(building_map_path)
        expected_size = config['resolution']
        
        if building_map.shape != (expected_size, expected_size):
            logger.warning(f"建築圖大小不符: {building_map.shape} vs 期望 ({expected_size}, {expected_size})")
            
            # 中心裁剪或填充
            h, w = building_map.shape
            if h > expected_size or w > expected_size:
                # 中心裁剪
                start_h = (h - expected_size) // 2
                start_w = (w - expected_size) // 2
                building_map_fixed = building_map[start_h:start_h+expected_size, 
                                                 start_w:start_w+expected_size]
                logger.info(f"已裁剪建築圖到 {building_map_fixed.shape}")
            else:
                # 填充
                pad_h = (expected_size - h) // 2
                pad_w = (expected_size - w) // 2
                building_map_fixed = np.pad(building_map, 
                                           ((pad_h, expected_size-h-pad_h), 
                                            (pad_w, expected_size-w-pad_w)), 
                                           mode='constant')
                logger.info(f"已填充建築圖到 {building_map_fixed.shape}")
            
            # 備份原始檔案並保存修正版本
            np.save(scene_dir / "2D_Building_Height_Map_original.npy", building_map)
            np.save(building_map_path, building_map_fixed)
            logger.info("已保存修正後的建築圖")


def analyze_results(scene_dir: Path, training_results: dict, data_dict: dict, 
                   logger: logging.Logger) -> dict:
    """分析結果並提供改進建議"""
    
    analysis = {
        'rmse_1st': training_results['first_unet']['final_rmse'],
        'rmse_2nd': training_results['second_unet']['final_rmse'],
        'improvement': training_results['improvement_rmse'],
        'improvement_percent': training_results['improvement_percent']
    }
    
    # 分析 RMSE 水平
    if analysis['rmse_2nd'] < 5:
        analysis['level'] = 'Excellent'
        analysis['message'] = '已達到論文水準！'
    elif analysis['rmse_2nd'] < 10:
        analysis['level'] = 'Good'
        analysis['message'] = '接近目標，可以進一步微調'
    elif analysis['rmse_2nd'] < 20:
        analysis['level'] = 'Fair'
        analysis['message'] = '仍有改進空間，建議調整超參數'
    else:
        analysis['level'] = 'Poor'
        analysis['message'] = '需要檢查數據處理和模型架構'
    
    # 提供具體建議
    suggestions = []
    
    if analysis['rmse_1st'] > 30:
        suggestions.append("1st U-Net RMSE 過高，建議：")
        suggestions.append("  - 檢查 UMa 模型計算是否正確")
        suggestions.append("  - 確認數據標準化策略")
        suggestions.append("  - 考慮使用預訓練權重")
    
    if analysis['improvement_percent'] < 20:
        suggestions.append("2nd U-Net 改善有限，建議：")
        suggestions.append("  - 增加稀疏點權重")
        suggestions.append("  - 檢查稀疏量測質量")
        suggestions.append("  - 增加訓練輪數")
    
    if data_dict.get('building_mask', np.zeros(1)).mean() > 0.5:
        suggestions.append("高建築密度場景，建議：")
        suggestions.append("  - 只在戶外區域評估")
        suggestions.append("  - 增加訓練數據多樣性")
    
    analysis['suggestions'] = suggestions
    
    # 保存分析結果
    with open(scene_dir / "analysis_results.json", 'w') as f:
        json.dump(analysis, f, indent=2)
    
    logger.info(f"分析結果: {analysis['level']} - {analysis['message']}")
    for suggestion in suggestions:
        logger.info(suggestion)
    
    return analysis


def main():
    """主函數"""
    parser = argparse.ArgumentParser(description='執行改進的機器學習流程')
    
    parser.add_argument('--scene_dir', type=str, required=True,
                       help='場景目錄路徑')
    parser.add_argument('--config_type', type=str, default='urban_512_improved',
                       choices=['urban_512_improved', 'ocean_4096_improved', 'custom'],
                       help='配置類型')
    parser.add_argument('--tile_size', type=int, default=512,
                       help='場景大小（僅 custom 類型使用）')
    parser.add_argument('--resolution', type=int, default=128,
                       help='解析度（僅 custom 類型使用）')
    parser.add_argument('--skip_gt', action='store_true',
                       help='跳過 Ground Truth 生成（如果已存在）')
    parser.add_argument('--force_regenerate', action='store_true',
                       help='強制重新生成所有數據')
    parser.add_argument('--pretrained_1st', type=str, default='',
                       help='第一階段 U-Net 預訓練權重路徑')
    parser.add_argument('--pretrained_2nd', type=str, default='',
                       help='第二階段 U-Net 預訓練權重路徑')
    parser.add_argument('--log_level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='日誌級別')
    
    args = parser.parse_args()
    
    # 設置日誌
    logger = setup_logging(args.log_level, "ml_pipeline_improved.log")
    
    # 驗證場景目錄
    scene_dir = Path(args.scene_dir)
    if not scene_dir.exists():
        logger.error(f"場景目錄不存在: {scene_dir}")
        return 1
    
    if not validate_scene_dir(scene_dir, logger):
        logger.error("場景目錄驗證失敗")
        return 1
    
    # 創建配置
    if args.config_type == 'urban_512_improved':
        config = create_improved_urban_config(str(scene_dir))
    elif args.config_type == 'ocean_4096_improved':
        config = create_improved_ocean_config(str(scene_dir))
    else:  # custom
        config = create_custom_config(str(scene_dir), args.tile_size, args.resolution)
    
    # 添加預訓練權重路徑（如果提供）
    if args.pretrained_1st:
        config['training']['pretrained_weights']['first_unet'] = args.pretrained_1st
    if args.pretrained_2nd:
        config['training']['pretrained_weights']['second_unet'] = args.pretrained_2nd
    
    logger.info("=" * 60)
    logger.info("開始執行改進的機器學習流程")
    logger.info("=" * 60)
    logger.info(f"場景目錄: {scene_dir}")
    logger.info(f"配置類型: {args.config_type}")
    logger.info(f"瓦片大小: {config['tile_size']}m")
    logger.info(f"解析度: {config['resolution']}px")
    logger.info(f"每像素大小: {config['tile_size']/config['resolution']:.1f}m")
    
    # 檢查並修正數據兼容性
    check_and_fix_data_compatibility(scene_dir, config, logger)
    
    start_time = time.time()
    
    try:
        # 步驟 1: Sionna GT 生成
        if args.force_regenerate or not (scene_dir / "S_full.npy").exists():
            logger.info("=" * 40)
            logger.info("步驟 1: Sionna GT 生成")
            logger.info("=" * 40)
            
            gt_generator = SionnaGTGenerator(config['scene_dir'], config['sionna'])
            gt_results = gt_generator.generate_and_save_gt()
            
            logger.info("✓ Sionna GT 生成完成")
        else:
            logger.info("Ground Truth 已存在，跳過生成")
        
        # 步驟 2: 資料預處理
        if args.force_regenerate or not (scene_dir / "inputs_1st.npy").exists():
            logger.info("=" * 40)
            logger.info("步驟 2: 資料預處理")
            logger.info("=" * 40)
            
            data_config = {**config['data_processing'], 
                          'tile_size': config['tile_size'],
                          'resolution': config['resolution']}
            
            processor = DataProcessor(config['scene_dir'], data_config)
            data_dict = processor.process_all_data()
            
            # 可視化數據
            if config['evaluation']['save_visualizations']:
                viz_path = Path(config['scene_dir']) / "data_visualization_improved.png"
                processor.visualize_data(data_dict, str(viz_path))
            
            logger.info("✓ 資料預處理完成")
        else:
            logger.info("載入現有預處理數據")
            data_dict = {
                'inputs_1st': np.load(scene_dir / "inputs_1st.npy"),
                'target_1st': np.load(scene_dir / "target_1st.npy"),
                'inputs_2nd_base': np.load(scene_dir / "inputs_2nd_base.npy"),
                'ground_truth': np.load(scene_dir / "S_full.npy"),
                'sparse_measurements': np.load(scene_dir / "S_sparse.npy"),
                'gt_mean': np.load(scene_dir / "gt_mean.npy").item() if (scene_dir / "gt_mean.npy").exists() else 0.0,
                'building_mask': np.load(scene_dir / "B_mask.npy") if (scene_dir / "B_mask.npy").exists() else None
            }
            
            # 計算標準化的 GT
            if 'ground_truth_normalized' not in data_dict:
                data_dict['ground_truth_normalized'] = data_dict['ground_truth'] - data_dict['gt_mean']
        
        # 步驟 3: 模型訓練
        logger.info("=" * 40)
        logger.info("步驟 3: 模型訓練")
        logger.info("=" * 40)
        
        trainer = UNetTrainer(config['scene_dir'], config['training'])
        training_results = trainer.train_full_pipeline(data_dict)
        
        logger.info("✓ 模型訓練完成")
        
        # 步驟 4: 模型評估
        logger.info("=" * 40)
        logger.info("步驟 4: 模型評估")
        logger.info("=" * 40)
        
        evaluator = ModelEvaluator(config['scene_dir'], config['evaluation'])
        evaluation_results = evaluator.evaluate_full_pipeline(training_results, data_dict)
        
        logger.info("✓ 模型評估完成")
        
        # 步驟 5: 結果分析
        logger.info("=" * 40)
        logger.info("步驟 5: 結果分析")
        logger.info("=" * 40)
        
        analysis = analyze_results(scene_dir, training_results, data_dict, logger)
        
        # 計算總時間
        total_time = time.time() - start_time
        
        # 最終報告
        logger.info("=" * 60)
        logger.info("執行完成！")
        logger.info("=" * 60)
        logger.info(f"總耗時: {total_time/60:.1f} 分鐘")
        logger.info(f"最終結果:")
        logger.info(f"  - 1st U-Net RMSE: {training_results['first_unet']['final_rmse']:.2f} dB")
        logger.info(f"  - 2nd U-Net RMSE: {training_results['second_unet']['final_rmse']:.2f} dB")
        logger.info(f"  - 改善: {training_results['improvement_rmse']:.2f} dB "
                   f"({training_results['improvement_percent']:.1f}%)")
        logger.info(f"  - 評估等級: {analysis['level']}")
        logger.info(f"所有輸出文件保存在: {scene_dir}")
        
        # 根據結果返回適當的退出碼
        if analysis['rmse_2nd'] < 10:
            return 0  # 成功
        elif analysis['rmse_2nd'] < 20:
            return 2  # 部分成功
        else:
            return 3  # 需要改進
        
    except Exception as e:
        logger.error(f"流程執行失敗: {e}")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())