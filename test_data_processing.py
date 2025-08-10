#!/usr/bin/env python3
"""
純數據處理測試（不導入訓練模組）
"""

import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_and_check_data():
    """載入並檢查數據"""
    scene_dir = Path(__file__).parent / "examples" / "scenes" / "25.048564746968957_121.51445267787273"
    
    # 檢查所有相關文件
    files_to_check = [
        'B128.npy', 'S_full.npy', 'Wmask128.npy',
        '2D_Building_Height_Map.npy', '2D_Water_Mask.npy'
    ]
    
    logger.info("📂 檢查數據文件:")
    available_files = {}
    for f in files_to_check:
        path = scene_dir / f
        if path.exists():
            data = np.load(path)
            available_files[f] = data
            logger.info(f"  ✅ {f}: {data.shape}, 範圍: [{data.min():.3f}, {data.max():.3f}]")
        else:
            logger.info(f"  ❌ {f}: 不存在")
    
    return available_files, scene_dir

def check_alignment_manually(B, UMa, S_full):
    """手動執行對齊檢查"""
    logger.info("\n🔍 執行對齊檢查:")
    
    # 確保尺寸一致
    if B.shape != S_full.shape or UMa.shape != S_full.shape:
        logger.error(f"尺寸不匹配! B:{B.shape}, UMa:{UMa.shape}, S_full:{S_full.shape}")
        return 0.0
    
    # 計算戶外區域相關係數
    outdoor_mask = (B == 0)
    if not outdoor_mask.any():
        logger.warning("沒有戶外像素！")
        return 0.0
    
    uma_outdoor = UMa[outdoor_mask]
    rsrp_outdoor = S_full[outdoor_mask]
    
    # 檢查有效值
    valid_mask = np.isfinite(uma_outdoor) & np.isfinite(rsrp_outdoor)
    if not valid_mask.any():
        logger.warning("沒有有效的數值對！")
        return 0.0
    
    uma_valid = uma_outdoor[valid_mask]
    rsrp_valid = rsrp_outdoor[valid_mask]
    
    correlation = np.corrcoef(uma_valid, rsrp_valid)[0, 1]
    
    logger.info(f"  戶外像素數: {outdoor_mask.sum()}")
    logger.info(f"  有效像素數: {valid_mask.sum()}")
    logger.info(f"  UMa 範圍: [{uma_valid.min():.1f}, {uma_valid.max():.1f}] dB")
    logger.info(f"  RSRP 範圍: [{rsrp_valid.min():.1f}, {rsrp_valid.max():.1f}] dBm")
    logger.info(f"  相關係數: {correlation:.3f}")
    
    return correlation

def create_uma_simple(resolution=128):
    """創建簡單的 UMa 路徑損失模型"""
    logger.info("\n🛠️ 創建簡單 UMa 模型:")
    
    # 基站位置（中心）
    tx_center = (resolution // 2, resolution // 2)
    
    # 創建距離圖
    Y, X = np.mgrid[0:resolution, 0:resolution]
    distance_m = np.hypot((X - tx_center[0]) * 4, (Y - tx_center[1]) * 4)  # 假設 4m/pixel
    distance_m = np.clip(distance_m, 1.0, None)  # 避免除零
    
    # 簡單路徑損失模型: PL = 32.4 + 20*log10(d_km) + 20*log10(f_MHz)
    frequency_ghz = 3.65
    path_loss_db = 32.4 + 20 * np.log10(distance_m / 1000) + 20 * np.log10(frequency_ghz * 1000)
    
    # 轉成 path gain (dB)
    path_gain = -path_loss_db
    
    logger.info(f"  距離範圍: [{distance_m.min():.1f}, {distance_m.max():.1f}] m")
    logger.info(f"  路徑增益範圍: [{path_gain.min():.1f}, {path_gain.max():.1f}] dB")
    
    return path_gain.astype(np.float32)

def test_standardization(B, UMa, S_full):
    """測試標準化功能"""
    logger.info("\n⚗️ 測試標準化:")
    
    # 建物標準化（只用>0像素）
    mask_b = B > 0
    if mask_b.any():
        b_mean, b_std = B[mask_b].mean(), B[mask_b].std()
        Bz = (B - b_mean) / (b_std + 1e-6)
        logger.info(f"  建物標準化: mean={b_mean:.1f}, std={b_std:.1f}")
    else:
        Bz = B.copy()
        logger.info("  建物: 無正值像素，跳過標準化")
    
    # UMa 標準化
    uma_mean, uma_std = UMa.mean(), UMa.std()
    UMaz = (UMa - uma_mean) / (uma_std + 1e-6)
    logger.info(f"  UMa 標準化: mean={uma_mean:.1f}, std={uma_std:.1f}")
    
    # 測試兩種目標模式
    logger.info(f"\n  💡 殘差模式:")
    Y_residual = S_full - UMa
    logger.info(f"    殘差範圍: [{Y_residual.min():.1f}, {Y_residual.max():.1f}] dB")
    
    logger.info(f"\n  💡 Z-score 模式:")
    s_mean, s_std = S_full.mean(), S_full.std()
    Y_zscore = (S_full - s_mean) / (s_std + 1e-6)
    logger.info(f"    Z-score 參數: mean={s_mean:.1f}, std={s_std:.1f}")
    logger.info(f"    Z-score 範圍: [{Y_zscore.min():.3f}, {Y_zscore.max():.3f}]")
    
    return {
        'Bz': Bz, 'UMaz': UMaz, 
        'Y_residual': Y_residual, 'Y_zscore': Y_zscore,
        'residual_meta': {'mode': 'residual'},
        'zscore_meta': {'mode': 'zscore', 's_mean': s_mean, 's_std': s_std}
    }

def main():
    logger.info("=== 純數據處理測試 ===")
    
    try:
        # 載入數據
        files, scene_dir = load_and_check_data()
        
        if 'B128.npy' not in files or 'S_full.npy' not in files:
            logger.error("❌ 缺少必要文件")
            return
        
        B = files['B128.npy']
        S_full = files['S_full.npy']
        
        # 創建 UMa 模型（如果不存在現成的）
        UMa = create_uma_simple(resolution=B.shape[0])
        
        # 對齊檢查
        correlation = check_alignment_manually(B, UMa, S_full)
        
        if abs(correlation) < 0.3:
            logger.warning("⚠️ 相關係數偏低，可能需要調整 UMa 模型")
        else:
            logger.info("✅ 對齊檢查通過")
        
        # 標準化測試
        std_results = test_standardization(B, UMa, S_full)
        
        # 創建可視化
        logger.info("\n📊 保存可視化結果:")
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 第一排：原始數據
        im1 = axes[0,0].imshow(B, cmap='viridis')
        axes[0,0].set_title('Building Heights')
        plt.colorbar(im1, ax=axes[0,0], shrink=0.8)
        
        im2 = axes[0,1].imshow(UMa, cmap='plasma') 
        axes[0,1].set_title('UMa Path Gain (dB)')
        plt.colorbar(im2, ax=axes[0,1], shrink=0.8)
        
        im3 = axes[0,2].imshow(S_full, cmap='magma')
        axes[0,2].set_title('RSRP Ground Truth (dBm)')
        plt.colorbar(im3, ax=axes[0,2], shrink=0.8)
        
        # 第二排：處理後數據
        im4 = axes[1,0].imshow(std_results['Bz'], cmap='viridis')
        axes[1,0].set_title('Normalized Buildings')
        plt.colorbar(im4, ax=axes[1,0], shrink=0.8)
        
        im5 = axes[1,1].imshow(std_results['Y_residual'], cmap='coolwarm', vmin=-20, vmax=20)
        axes[1,1].set_title('Residual Target (±20 dB)')
        plt.colorbar(im5, ax=axes[1,1], shrink=0.8)
        
        # 散點圖
        outdoor_mask = (B == 0)
        if outdoor_mask.any():
            sample_size = min(2000, outdoor_mask.sum())
            indices = np.random.choice(np.where(outdoor_mask.ravel())[0], sample_size, replace=False)
            axes[1,2].scatter(UMa.ravel()[indices], S_full.ravel()[indices], 
                            alpha=0.6, s=1, c='blue')
            axes[1,2].set_xlabel('UMa Path Gain (dB)')
            axes[1,2].set_ylabel('RSRP (dBm)')
            axes[1,2].set_title(f'Correlation: {correlation:.3f}')
            axes[1,2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        viz_path = scene_dir / "data_processing_test.png"
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        logger.info(f"  保存至: {viz_path}")
        plt.show()
        
        logger.info("\n🎉 數據處理測試完成！")
        
        # 總結
        logger.info(f"\n📋 總結:")
        logger.info(f"  對齊相關係數: {correlation:.3f}")
        logger.info(f"  數據尺寸: {B.shape}")
        logger.info(f"  戶外像素比例: {(B == 0).mean()*100:.1f}%")
        
        if correlation > 0.3:
            logger.info("✅ 可以進行後續訓練")
        else:
            logger.warning("⚠️ 建議先修正對齊問題")
            
    except Exception as e:
        logger.error(f"❌ 測試失敗: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()