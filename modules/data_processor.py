"""
資料預處理模組

將建物圖、水體遮罩、TX通道、3GPP UMa先驗對齊成統一格式，
並生成稀疏量測數據用於訓練。
"""

import numpy as np
import os
import sys
from pathlib import Path
import logging
import matplotlib.pyplot as plt

# 添加 geo2sigmap 到路徑
project_root = Path(__file__).parent.parent  # ml_pipeline 目錄
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from scene_generation.empirical_pathloss_model import pathloss_38901
except ImportError as e:
    logging.warning(f"無法導入 empirical_pathloss_model: {e}")
    pathloss_38901 = None


class DataProcessor:
    """資料預處理器"""
    
    def __init__(self, scene_dir: str, config: dict):
        """
        初始化資料處理器
        
        Args:
            scene_dir: 場景目錄路徑
            config: 配置字典
        """
        self.scene_dir = Path(scene_dir)
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 從配置獲取參數
        self.tile_size = config.get('tile_size', 4096)
        self.resolution = config.get('resolution', 128)
        self.ds_factor = self.tile_size // self.resolution
        
    def load_building_and_water_maps(self):
        """載入建物圖和水體遮罩"""
        # 載入建物圖
        building_path = self.scene_dir / "2D_Building_Height_Map.npy"
        if not building_path.exists():
            raise FileNotFoundError(f"建物圖不存在: {building_path}")
        
        B_full = np.load(building_path)
        
        # 載入水體遮罩
        water_path = self.scene_dir / "2D_Water_Mask.npy"
        if water_path.exists():
            W_full = np.load(water_path)
        else:
            self.logger.warning("水體遮罩不存在，使用零遮罩")
            W_full = np.zeros_like(B_full)
        
        # 檢查是否需要下採樣
        if B_full.shape[0] == self.resolution:
            # 建物圖已經是目標解析度
            B = B_full.astype(np.float32)
            actual_ds_factor = 1
        else:
            # 需要下採樣建物圖
            B = B_full[::self.ds_factor, ::self.ds_factor].astype(np.float32)
            actual_ds_factor = self.ds_factor
        
        # 處理水體遮罩，確保與建物圖大小一致
        if W_full.shape[0] == self.resolution:
            # 水體遮罩已經是目標解析度
            W = (W_full > 0).astype(np.float32)
        else:
            # 需要下採樣水體遮罩
            w_ds_factor = W_full.shape[0] // self.resolution
            W = (W_full[::w_ds_factor, ::w_ds_factor] > 0).astype(np.float32)
        
        # 更新實際使用的下採樣因子
        self.actual_ds_factor = actual_ds_factor
        
        self.logger.info(f"建物圖: {B.shape}, 高度範圍: {B.min():.1f}~{B.max():.1f}m")
        self.logger.info(f"水體遮罩: {W.shape}, 水體像素數: {int(W.sum())}")
        
        return B, W
    
    def create_tx_channel(self):
        """創建 TX 位置通道（高斯分佈）"""
        tx_config = self.config.get('tx_channel', {})
        
        # TX 位置 (pixel 坐標)
        tx_xy_pix = tx_config.get('position_pixel', (self.resolution//2, self.resolution//2))
        tx_height = tx_config.get('height', 100.0)
        sigma = tx_config.get('sigma', 3.0)
        
        # 創建網格
        Y, X = np.mgrid[0:self.resolution, 0:self.resolution]
        
        # 高斯分佈
        TX = np.exp(-((X - tx_xy_pix[0])**2 + (Y - tx_xy_pix[1])**2) / (2 * sigma**2))
        TX = TX.astype(np.float32)
        TX *= (tx_height / np.max(TX))  # 正規化到 tx_height
        
        self.logger.info(f"TX 通道: {TX.shape}, 峰值: {TX.max():.1f}")
        
        return TX
    
    def create_uma_prior(self):
        """創建 3GPP UMa 路徑損失先驗"""
        if pathloss_38901 is None:
            self.logger.warning("pathloss_38901 不可用，使用簡單距離模型")
            return self._create_simple_distance_model()
        
        uma_config = self.config.get('uma_prior', {})
        frequency = uma_config.get('frequency', 3.65)  # GHz
        h_bs = uma_config.get('h_bs', 100)
        h_ut = uma_config.get('h_ut', 2)
        
        # TX 位置
        tx_config = self.config.get('tx_channel', {})
        tx_xy_pix = tx_config.get('position_pixel', (self.resolution//2, self.resolution//2))
        
        # 計算最大距離
        max_dist = int(np.hypot(self.resolution * self.actual_ds_factor, self.resolution * self.actual_ds_factor))
        dist = np.arange(0, max_dist + 1000, 1)
        
        # 計算路徑損失
        pl_dB, _ = pathloss_38901(dist, frequency, h_bs=h_bs, h_ut=h_ut)
        
        # 創建 UMa 地圖
        UMa = np.zeros((self.resolution, self.resolution), np.float32)
        
        for r in range(self.resolution):
            for c in range(self.resolution):
                # 計算距離（考慮實際解析度）
                d = int(np.hypot((tx_xy_pix[1] - r) * self.actual_ds_factor, 
                               (tx_xy_pix[0] - c) * self.actual_ds_factor))
                d = np.clip(d, 0, len(pl_dB) - 1)
                UMa[r, c] = -pl_dB[d]  # 轉成 path gain (dB)
        
        self.logger.info(f"UMa 先驗: {UMa.shape}, 範圍: {UMa.min():.1f}~{UMa.max():.1f} dB")
        
        return UMa
    
    def _create_simple_distance_model(self):
        """創建簡單的距離衰減模型（當 pathloss_38901 不可用時）"""
        tx_config = self.config.get('tx_channel', {})
        tx_xy_pix = tx_config.get('position_pixel', (self.resolution//2, self.resolution//2))
        
        # 簡單的對數距離模型: PL = 20*log10(d) + 20*log10(f) + 32.4
        Y, X = np.mgrid[0:self.resolution, 0:self.resolution]
        distance_m = np.hypot((X - tx_xy_pix[0]) * self.actual_ds_factor, 
                             (Y - tx_xy_pix[1]) * self.actual_ds_factor)
        distance_m = np.clip(distance_m, 1.0, None)  # 避免除零
        
        frequency_ghz = self.config.get('uma_prior', {}).get('frequency', 3.65)
        path_loss_db = 20 * np.log10(distance_m) + 20 * np.log10(frequency_ghz) + 32.4
        
        UMa = -path_loss_db.astype(np.float32)  # 轉成 path gain
        
        self.logger.info(f"簡單 UMa 模型: {UMa.shape}, 範圍: {UMa.min():.1f}~{UMa.max():.1f} dB")
        
        return UMa
    
    def normalize_building_data(self, B):
        """標準化建物數據"""
        Bz = B.copy()
        if np.any(B > 0):
            b_mean, b_std = B[B > 0].mean(), B[B > 0].std()
            Bz = (B - b_mean) / (b_std + 1e-6)
            self.logger.info(f"建物標準化: mean={b_mean:.1f}, std={b_std:.1f}")
        else:
            self.logger.warning("沒有建物數據進行標準化")
        
        return Bz
    
    def create_sparse_measurements(self, ground_truth, n_samples=200):
        """
        創建稀疏量測
        
        Args:
            ground_truth: Ground truth RSRP 地圖
            n_samples: 稀疏量測點數
            
        Returns:
            稀疏量測地圖和遮罩
        """
        np.random.seed(self.config.get('sparse_seed', 42))
        
        # 隨機選擇量測位置
        yy = np.random.randint(0, self.resolution, n_samples)
        xx = np.random.randint(0, self.resolution, n_samples)
        
        # 建立稀疏量測地圖和遮罩
        S_sparse = np.zeros_like(ground_truth, np.float32)
        S_sparse[yy, xx] = ground_truth[yy, xx]
        
        M = np.zeros_like(ground_truth, np.float32)
        M[yy, xx] = 1.0
        
        coverage_ratio = M.sum() / (self.resolution * self.resolution)
        self.logger.info(f"稀疏量測: {n_samples} 點, 覆蓋率: {coverage_ratio*100:.2f}%")
        
        return S_sparse, M
    
    def process_all_data(self):
        """處理所有數據並返回訓練用的數據集"""
        self.logger.info("開始處理數據...")
        
        # 1. 載入建物和水體
        B, W = self.load_building_and_water_maps()
        
        # 2. 創建 TX 通道
        TX = self.create_tx_channel()
        
        # 3. 創建 UMa 先驗
        UMa = self.create_uma_prior()
        
        # 4. 載入 Ground Truth
        gt_path = self.scene_dir / "S_full.npy"
        if not gt_path.exists():
            raise FileNotFoundError(f"Ground Truth 不存在: {gt_path}")
        
        S_full_raw = np.load(gt_path).astype(np.float32)
        
        # 確保 Ground Truth 與其他數據大小一致
        if S_full_raw.shape[0] == self.resolution:
            S_full = S_full_raw
        else:
            # 需要下採樣 Ground Truth
            gt_ds_factor = S_full_raw.shape[0] // self.resolution
            S_full = S_full_raw[::gt_ds_factor, ::gt_ds_factor]
            self.logger.info(f"Ground Truth 已下採樣: {S_full_raw.shape} -> {S_full.shape}")
        
        self.logger.info(f"Ground Truth: {S_full.shape}, 範圍: {S_full.min():.2f}~{S_full.max():.2f} dBm")
        
        # 5. 標準化建物數據
        Bz = self.normalize_building_data(B)
        
        # 6. 創建稀疏量測
        sparse_config = self.config.get('sparse_measurements', {})
        n_samples = sparse_config.get('n_samples', 200)
        S_sparse, M = self.create_sparse_measurements(S_full, n_samples)
        
        # 7. 組合輸入通道
        # 1st U-Net: 建物 + TX + UMa
        inputs_1st = np.stack([Bz, TX, UMa], axis=0)  # (3, 128, 128)
        target_1st = S_full[None]  # (1, 128, 128)
        
        # 2nd U-Net: 建物 + TX + UMa + 稀疏量測 + 遮罩 (1st U-Net 輸出稍後添加)
        inputs_2nd_base = np.stack([Bz, TX, UMa, S_sparse, M], axis=0)  # (5, 128, 128)
        
        # 8. 保存處理後的數據
        save_dir = self.scene_dir
        np.save(save_dir / "inputs_1st.npy", inputs_1st)
        np.save(save_dir / "target_1st.npy", target_1st)
        np.save(save_dir / "inputs_2nd_base.npy", inputs_2nd_base)
        np.save(save_dir / "S_sparse.npy", S_sparse)
        np.save(save_dir / "M_mask.npy", M)
        
        self.logger.info("數據處理完成，結果已保存")
        
        return {
            'building': B,
            'water': W,
            'building_normalized': Bz,
            'tx_channel': TX,
            'uma_prior': UMa,
            'ground_truth': S_full,
            'sparse_measurements': S_sparse,
            'measurement_mask': M,
            'inputs_1st': inputs_1st,
            'target_1st': target_1st,
            'inputs_2nd_base': inputs_2nd_base
        }
    
    def visualize_data(self, data_dict, save_path=None):
        """可視化處理後的數據"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 第一排：原始數據
        im1 = axes[0,0].imshow(data_dict['building'], cmap='viridis')
        axes[0,0].set_title('建物高度 (m)')
        plt.colorbar(im1, ax=axes[0,0])
        
        im2 = axes[0,1].imshow(data_dict['water'], cmap='Blues', alpha=0.7)
        axes[0,1].set_title('水體遮罩')
        plt.colorbar(im2, ax=axes[0,1])
        
        im3 = axes[0,2].imshow(data_dict['tx_channel'], cmap='Reds')
        axes[0,2].set_title('TX位置通道')
        plt.colorbar(im3, ax=axes[0,2])
        
        # 第二排：處理後數據
        im4 = axes[1,0].imshow(data_dict['building_normalized'], cmap='viridis')
        axes[1,0].set_title('建物標準化')
        plt.colorbar(im4, ax=axes[1,0])
        
        im5 = axes[1,1].imshow(data_dict['uma_prior'], cmap='plasma')
        axes[1,1].set_title('UMa 先驗 (dB)')
        plt.colorbar(im5, ax=axes[1,1])
        
        im6 = axes[1,2].imshow(data_dict['ground_truth'], cmap='magma')
        axes[1,2].set_title('RSRP Ground Truth (dBm)')
        plt.colorbar(im6, ax=axes[1,2])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"可視化結果已保存: {save_path}")
        
        plt.show()


def create_default_data_config(tile_size=4096, resolution=128):
    """創建默認的數據處理配置"""
    return {
        'tile_size': tile_size,
        'resolution': resolution,
        'tx_channel': {
            'position_pixel': (resolution//2, resolution//2),
            'height': 100.0,
            'sigma': 3.0
        },
        'uma_prior': {
            'frequency': 3.65,  # GHz
            'h_bs': 100,        # 基站高度 (m)
            'h_ut': 2           # 用戶終端高度 (m)
        },
        'sparse_measurements': {
            'n_samples': 200
        },
        'sparse_seed': 42
    }