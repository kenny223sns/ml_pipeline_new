#!/usr/bin/env python3
"""
只測試數據處理部分（Step 1-2）
"""

import sys
import logging
from pathlib import Path
import numpy as np

# 添加模組路徑
sys.path.insert(0, str(Path(__file__).parent))

from modules.data_processor import DataProcessor, create_default_data_config

# 設置日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # 場景目錄
    scene_dir = Path(__file__).parent / "examples" / "scenes" / "25.048564746968957_121.51445267787273"
    
    logger.info(f"=== 測試數據處理部分 ===")
    logger.info(f"場景: {scene_dir}")
    
    try:
        # Step 1-2: 資料處理
        logger.info("\n🔄 Step 1-2: 優化版資料處理")
        data_config = create_default_data_config()
        data_processor = DataProcessor(str(scene_dir), data_config)
        
        # 測試對齊檢查
        B, W = data_processor.load_building_and_water_maps()
        TX = data_processor.create_tx_channel()
        UMa = data_processor.create_uma_prior()
        
        # 載入 Ground Truth
        gt_path = scene_dir / "S_full.npy"
        S_full = np.load(gt_path).astype(np.float32)
        
        logger.info(f"\n📊 數據尺寸檢查:")
        logger.info(f"  建物圖 (B): {B.shape}")
        logger.info(f"  水體遮罩 (W): {W.shape}") 
        logger.info(f"  TX 通道: {TX.shape}")
        logger.info(f"  UMa 先驗: {UMa.shape}")
        logger.info(f"  Ground Truth: {S_full.shape}")
        
        # 執行對齊檢查
        correlation = data_processor.check_alignment(B, UMa, S_full, 
                                                   str(scene_dir / "alignment_check_test.png"))
        
        logger.info(f"\n✅ 對齊檢查完成！")
        logger.info(f"  相關係數: {correlation:.3f}")
        
        if abs(correlation) < 0.3:
            logger.warning("⚠️ 相關係數偏低，可能需要檢查對齊")
        else:
            logger.info("✅ 對齊檢查通過")
        
        # 測試標準化
        logger.info(f"\n🔄 測試標準化功能:")
        
        for mode in ['residual', 'zscore']:
            logger.info(f"\n--- {mode.upper()} 模式 ---")
            Bz, TXz, UMaz, Y_target, norm_meta = data_processor.standardize_all_channels(
                B, TX, UMa, S_full, mode=mode
            )
            
            logger.info(f"標準化結果:")
            logger.info(f"  Bz 範圍: [{Bz.min():.3f}, {Bz.max():.3f}]")
            logger.info(f"  TXz 範圍: [{TXz.min():.3f}, {TXz.max():.3f}]") 
            logger.info(f"  UMaz 範圍: [{UMaz.min():.3f}, {UMaz.max():.3f}]")
            logger.info(f"  Y_target 範圍: [{Y_target.min():.3f}, {Y_target.max():.3f}]")
        
        logger.info(f"\n🎉 數據處理測試完成！")
        
    except Exception as e:
        logger.error(f"❌ 測試失敗: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()