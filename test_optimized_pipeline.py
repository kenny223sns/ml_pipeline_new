#!/usr/bin/env python3
"""
測試優化版 ML Pipeline

執行步驟：
1. Step 1-2: 對齊檢查 + 統一標準化
2. Step 3-4: 戶外遮罩 + 校準頭訓練
3. Step 5-6: 混合損失 + 評估

用法：
python test_optimized_pipeline.py [--mode residual|zscore] [--scene scene_name]
"""

import sys
import logging
from pathlib import Path
import argparse
import numpy as np

# 添加模組路徑
sys.path.insert(0, str(Path(__file__).parent))

from modules.data_processor import DataProcessor, create_default_data_config
from modules.trainer import UNetTrainer, create_default_training_config
from modules.evaluator import ModelEvaluator, create_default_evaluation_config

# 設置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('optimized_pipeline.log')
    ]
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description='測試優化版 ML Pipeline')
    parser.add_argument('--mode', choices=['residual', 'zscore'], default='residual',
                      help='目標處理模式：residual（殘差學習）或 zscore（標準化）')
    parser.add_argument('--scene', default='25.048564746968957_121.51445267787273',
                      help='場景名稱')
    parser.add_argument('--epochs1', type=int, default=100,
                      help='1st U-Net 訓練輪數')
    parser.add_argument('--epochs2', type=int, default=100,
                      help='2nd U-Net 訓練輪數')
    
    args = parser.parse_args()
    
    # 場景目錄
    scene_dir = Path(__file__).parent / "examples" / "scenes" / args.scene
    
    if not scene_dir.exists():
        logger.error(f"場景目錄不存在: {scene_dir}")
        return
    
    logger.info(f"=== 開始測試優化版 ML Pipeline ===")
    logger.info(f"  場景: {args.scene}")
    logger.info(f"  模式: {args.mode}")
    logger.info(f"  訓練輪數: 1st={args.epochs1}, 2nd={args.epochs2}")
    
    try:
        # Step 1-2: 資料處理（對齊檢查 + 統一標準化）
        logger.info("\n🔄 Step 1-2: 優化版資料處理")
        data_config = create_default_data_config()
        data_processor = DataProcessor(str(scene_dir), data_config)
        data_dict = data_processor.process_all_data(target_mode=args.mode)
        
        # 檢查對齊結果
        correlation = data_dict['alignment_correlation']
        if abs(correlation) < 0.3:
            logger.warning(f"⚠️ 對齊相關係數偏低: {correlation:.3f}")
            logger.warning("建議檢查空間對齊或 UMa 參數設定")
        else:
            logger.info(f"✅ 對齊檢查通過: {correlation:.3f}")
        
        # Step 3-6: 訓練（戶外遮罩 + 校準頭 + 混合損失）
        logger.info("\n🔄 Step 3-6: 優化版訓練")
        training_config = create_default_training_config()
        
        # 調整訓練輪數
        training_config['first_unet']['epochs'] = args.epochs1
        training_config['second_unet']['epochs'] = args.epochs2
        
        trainer = UNetTrainer(str(scene_dir), training_config)
        training_results = trainer.train_full_pipeline(data_dict)
        
        # Step 9: 評估（戶外遮罩 + 反標準化）
        logger.info("\n🔄 Step 9: 優化版評估")
        eval_config = create_default_evaluation_config()
        evaluator = ModelEvaluator(str(scene_dir), eval_config)
        
        # 載入必要數據進行評估
        ground_truth_original = data_dict['ground_truth']  # 原始 GT
        uma_prior = data_dict['uma_prior']  # UMa 先驗（殘差模式需要）
        outdoor_mask = data_dict['outdoor_mask']  # 戶外遮罩
        
        # 反標準化預測結果
        pred1_norm = training_results['first_unet']['prediction']
        pred2_norm = training_results['second_unet']['prediction']
        
        pred1_original = evaluator.denormalize_predictions(pred1_norm, uma_prior)
        pred2_original = evaluator.denormalize_predictions(pred2_norm, uma_prior)
        
        # 計算戶外區域的指標
        metrics1 = evaluator.compute_metrics(ground_truth_original, pred1_original, 
                                           outdoor_mask=outdoor_mask)
        metrics2 = evaluator.compute_metrics(ground_truth_original, pred2_original, 
                                           outdoor_mask=outdoor_mask)
        
        # 結果報告
        logger.info("\n📊 最終結果報告")
        logger.info("="*50)
        logger.info(f"對齊檢查相關係數: {correlation:.3f}")
        logger.info(f"戶外像素比例: {outdoor_mask.mean()*100:.1f}%")
        logger.info(f"評估像素數量: {metrics1['num_pixels']}")
        logger.info(f"")
        logger.info(f"1st U-Net (訓練域 RMSE): {training_results['first_unet']['final_rmse']:.3f} dB")
        logger.info(f"1st U-Net (評估域 RMSE): {metrics1['rmse']:.3f} dB")
        logger.info(f"1st U-Net (評估域 MAE):  {metrics1['mae']:.3f} dB")
        logger.info(f"")
        logger.info(f"2nd U-Net (訓練域 RMSE): {training_results['second_unet']['final_rmse']:.3f} dB")
        logger.info(f"2nd U-Net (評估域 RMSE): {metrics2['rmse']:.3f} dB")
        logger.info(f"2nd U-Net (評估域 MAE):  {metrics2['mae']:.3f} dB")
        logger.info(f"")
        
        # 改善幅度
        rmse_improvement = metrics1['rmse'] - metrics2['rmse']
        improvement_percent = rmse_improvement / metrics1['rmse'] * 100
        logger.info(f"RMSE 改善: {rmse_improvement:.3f} dB ({improvement_percent:.1f}%)")
        
        # 成功判定
        if metrics2['rmse'] < 15:
            logger.info("🎉 優化成功！RMSE < 15 dB")
            if metrics2['rmse'] < 10:
                logger.info("🏆 優秀結果！RMSE < 10 dB")
        elif metrics2['rmse'] < 25:
            logger.info("✅ 有效改善！RMSE < 25 dB")
        else:
            logger.warning("⚠️ 仍需進一步優化")
        
        # 保存最終結果
        final_results = {
            'correlation': correlation,
            'metrics_1st': metrics1,
            'metrics_2nd': metrics2,
            'improvement_rmse': rmse_improvement,
            'improvement_percent': improvement_percent,
            'mode': args.mode,
            'scene': args.scene
        }
        np.save(scene_dir / "final_optimized_results.npy", final_results)
        
        logger.info(f"\n✅ 測試完成！結果已保存到 {scene_dir}")
        
    except Exception as e:
        logger.error(f"❌ 測試失敗: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()