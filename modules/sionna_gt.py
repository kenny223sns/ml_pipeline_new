"""
Sionna RT Ground Truth 生成模組

使用 Sionna RT 基於 3D 場景生成精確的 Path Gain，
再透過 link budget 轉換為 RSRP 作為訓練用的 Ground Truth。
"""

import numpy as np
import os
from pathlib import Path
import logging

try:
    import sionna.rt
    from sionna.rt import load_scene, Transmitter, PlanarArray, RadioMapSolver
    SIONNA_AVAILABLE = True
except ImportError:
    SIONNA_AVAILABLE = False
    logging.warning("Sionna 未安裝，將跳過 GT 生成")


class SionnaGTGenerator:
    """Sionna RT Ground Truth 生成器"""
    
    def __init__(self, scene_dir: str, config: dict):
        """
        初始化 GT 生成器
        
        Args:
            scene_dir: 場景目錄路徑
            config: 配置字典，包含頻率、發射功率等參數
        """
        self.scene_dir = Path(scene_dir)
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        if not SIONNA_AVAILABLE:
            raise ImportError("需要安裝 Sionna RT: pip install sionna")
    
    def setup_scene(self):
        """設置 Sionna 場景和天線陣列"""
        # 載入場景
        scene_xml = self.scene_dir / "scene.xml"
        if not scene_xml.exists():
            raise FileNotFoundError(f"場景文件不存在: {scene_xml}")
        
        self.scene = load_scene(str(scene_xml))
        
        # 配置發射天線陣列 (等向性)
        self.scene.tx_array = PlanarArray(
            num_rows=1,
            num_cols=1,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="iso",
            polarization="V"
        )
        
        # 配置接收天線陣列
        self.scene.rx_array = PlanarArray(
            num_rows=1,
            num_cols=1,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="dipole",
            polarization="cross"
        )
        
        # 設置頻率和合成天線陣列
        self.scene.frequency = self.config.get('frequency', 3.65e9)
        self.scene.synthetic_array = True
        
        # 添加發射機
        tx_config = self.config.get('transmitter', {})
        tx = Transmitter(
            name="tx",
            position=tx_config.get('position', [0, 0, 100]),
            orientation=tx_config.get('orientation', [-1 * (210 - 90) / 180 * np.pi, 0, 0])
        )
        self.scene.add(tx)
        
        self.logger.info("Sionna 場景配置完成")
    
    def generate_radio_map(self):
        """生成 Radio Map"""
        rm_config = self.config.get('radio_map', {})
        
        # 創建 Radio Map 求解器
        rm_solver = RadioMapSolver()
        
        # 生成 Radio Map
        rm = rm_solver(
            self.scene,
            max_depth=rm_config.get('max_depth', 5),
            samples_per_tx=rm_config.get('samples_per_tx', 10**7),
            cell_size=rm_config.get('cell_size', (32, 32)),
            center=rm_config.get('center', [0, 0, 1.5]),
            size=rm_config.get('size', [4096, 4096]),
            orientation=rm_config.get('orientation', [0, 0, 0]),
            refraction=False,
            diffuse_reflection=True
        )
        
        return rm
    
    def compute_rsrp(self, path_gain_linear):
        """
        計算 RSRP
        
        Args:
            path_gain_linear: 線性尺度的 Path Gain
            
        Returns:
            RSRP in dBm
        """
        # 轉換為 dB
        path_gain_linear = np.clip(path_gain_linear, 1e-12, None)
        path_gain_db = 10 * np.log10(path_gain_linear)
        
        # Link budget 參數
        link_budget = self.config.get('link_budget', {})
        ptx = link_budget.get('ptx_dbm', 30.0)
        gtx = link_budget.get('gtx_db', 15.0)  
        grx = link_budget.get('grx_db', 15.0)
        insertion_loss = link_budget.get('insertion_loss_db', 0.0)
        
        # 計算 RSRP
        rsrp = ptx + gtx + grx - insertion_loss + path_gain_db
        
        return rsrp.astype(np.float32)
    
    def generate_and_save_gt(self):
        """生成並保存 Ground Truth"""
        self.logger.info("開始生成 Ground Truth...")
        
        # 設置場景
        self.setup_scene()
        
        # 生成 Radio Map
        rm = self.generate_radio_map()
        
        # 提取 Path Gain
        path_gain_linear = rm.path_gain.numpy()[0]  # (128, 128)
        
        # 計算 RSRP
        rsrp = self.compute_rsrp(path_gain_linear)
        
        # 保存結果
        np.save(self.scene_dir / "PG_linear.npy", path_gain_linear)
        np.save(self.scene_dir / "PG_dB.npy", 10 * np.log10(np.clip(path_gain_linear, 1e-12, None)))
        np.save(self.scene_dir / "S_full.npy", rsrp)
        
        self.logger.info(f"Ground Truth 已儲存至 {self.scene_dir}")
        self.logger.info(f"Path Gain 範圍: {10*np.log10(np.clip(path_gain_linear, 1e-12, None)).min():.2f} ~ "
                        f"{10*np.log10(np.clip(path_gain_linear, 1e-12, None)).max():.2f} dB")
        self.logger.info(f"RSRP 範圍: {rsrp.min():.2f} ~ {rsrp.max():.2f} dBm")
        
        return {
            'path_gain_linear': path_gain_linear,
            'path_gain_db': 10 * np.log10(np.clip(path_gain_linear, 1e-12, None)),
            'rsrp': rsrp
        }


def create_default_sionna_config(tile_size=4096, resolution=128):
    """
    創建默認的 Sionna 配置
    
    Args:
        tile_size: 場景大小（米）
        resolution: 解析度（pixel）
        
    Returns:
        配置字典
    """
    cell_size = tile_size // resolution
    
    return {
        'frequency': 3.65e9,
        'transmitter': {
            'position': [0, 0, 100],
            'orientation': [-1 * (210 - 90) / 180 * np.pi, 0, 0]
        },
        'radio_map': {
            'max_depth': 5,
            'samples_per_tx': 10**7,
            'cell_size': (cell_size, cell_size),
            'center': [0, 0, 1.5],
            'size': [tile_size, tile_size],
            'orientation': [0, 0, 0]
        },
        'link_budget': {
            'ptx_dbm': 30.0,
            'gtx_db': 15.0,
            'grx_db': 15.0,
            'insertion_loss_db': 0.0
        }
    }