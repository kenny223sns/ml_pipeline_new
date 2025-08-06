"""
配置範例文件

這個文件包含了完整機器學習流程的所有配置選項。
使用者可以複製並修改這個文件來適應不同的場景。
"""

import os
from pathlib import Path

def create_config(scene_dir: str, tile_size: int = 4096, resolution: int = 128):
    """
    創建完整的配置字典
    
    Args:
        scene_dir: 場景目錄路徑
        tile_size: 場景大小（米）
        resolution: 解析度（pixel）
        
    Returns:
        配置字典
    """
    
    # 基本配置
    config = {
        'scene_dir': scene_dir,
        'tile_size': tile_size,
        'resolution': resolution,
        'cell_size': tile_size // resolution,  # 每個像素代表多少米
        
        # Sionna RT Ground Truth 生成配置
        'sionna': {
            'frequency': 3.65e9,  # 頻率 (Hz)
            'transmitter': {
                'position': [0, 0, 100],  # TX 位置 [x, y, z] (米)
                'orientation': [-1 * (210 - 90) / 180 * 3.14159, 0, 0]  # 方向角
            },
            'radio_map': {
                'max_depth': 5,              # 最大反射次數
                'samples_per_tx': 10**7,     # 每個TX的採樣數
                'cell_size': (tile_size // resolution, tile_size // resolution),
                'center': [0, 0, 1.5],       # Radio map 中心
                'size': [tile_size, tile_size],  # 覆蓋範圍
                'orientation': [0, 0, 0]     # 方向
            },
            'link_budget': {
                'ptx_dbm': 30.0,      # 發射功率 (dBm)
                'gtx_db': 15.0,       # 發射天線增益 (dB)
                'grx_db': 15.0,       # 接收天線增益 (dB)
                'insertion_loss_db': 0.0  # 插入損耗 (dB)
            }
        },
        
        # 資料預處理配置
        'data_processing': {
            'tx_channel': {
                'position_pixel': (resolution//2, resolution//2),  # TX位置（像素座標）
                'height': 100.0,      # TX高度（用於正規化）
                'sigma': 3.0          # 高斯擴散半徑
            },
            'uma_prior': {
                'frequency': 3.65,    # 頻率 (GHz)
                'h_bs': 100,          # 基站高度 (m)
                'h_ut': 2             # 用戶終端高度 (m)
            },
            'sparse_measurements': {
                'n_samples': 200      # 稀疏量測點數
            },
            'sparse_seed': 42         # 隨機種子
        },
        
        # 訓練配置
        'training': {
            'first_unet': {
                'epochs': 200,             # 訓練輪數
                'learning_rate': 1e-3,     # 學習率
                'weight_decay': 1e-4       # 權重衰減
            },
            'second_unet': {
                'epochs': 200,             # 訓練輪數
                'learning_rate': 5e-4,     # 學習率
                'weight_decay': 1e-4,      # 權重衰減
                'weight_full': 0.5,        # 全圖損失權重
                'weight_sparse': 0.5,      # 稀疏點損失權重
                'weight_smooth': 1e-3      # 平滑項權重
            }
        },
        
        # 評估配置
        'evaluation': {
            'percentile_range': [5, 95],   # 可視化動態範圍百分位數
            'error_range': [-10, 10],      # 誤差圖範圍 (dB)
            'generate_report': True,       # 是否生成詳細報告
            'save_visualizations': True    # 是否保存可視化結果
        },
        
        # 流程控制
        'pipeline': {
            'generate_gt': True,           # 是否生成 Ground Truth
            'process_data': True,          # 是否進行資料預處理
            'train_models': True,          # 是否訓練模型
            'evaluate_results': True,      # 是否評估結果
            'save_intermediate': True      # 是否保存中間結果
        }
    }
    
    return config


# 預定義的場景配置
SCENE_CONFIGS = {
    # 4096m 高解析度場景（適合海洋場景）
    'ocean_4096': {
        'tile_size': 4096,
        'resolution': 128,
        'description': '4096米海洋場景，32m/pixel解析度'
    },
    
    # 512m 城市場景
    'urban_512': {
        'tile_size': 512,
        'resolution': 128,
        'description': '512米城市場景，4m/pixel解析度'
    },
    
    # 2048m 郊區場景
    'suburban_2048': {
        'tile_size': 2048,
        'resolution': 128,
        'description': '2048米郊區場景，16m/pixel解析度'
    }
}


def create_ocean_config(scene_dir: str):
    """創建海洋場景的專用配置"""
    config = create_config(scene_dir, tile_size=4096, resolution=128)
    
    # 海洋場景特殊設置
    config['sionna']['transmitter']['position'] = [0, 0, 100]  # 較高的發射點
    config['data_processing']['sparse_measurements']['n_samples'] = 300  # 更多稀疏點
    config['training']['first_unet']['epochs'] = 250  # 更多訓練輪數
    config['training']['second_unet']['epochs'] = 250
    
    return config


def create_urban_config(scene_dir: str):
    """創建城市場景的專用配置"""
    config = create_config(scene_dir, tile_size=512, resolution=128)
    
    # 城市場景特殊設置
    config['sionna']['transmitter']['position'] = [0, 0, 50]  # 較低的發射點
    config['sionna']['radio_map']['max_depth'] = 8  # 更多反射
    config['data_processing']['sparse_measurements']['n_samples'] = 150
    
    return config


# 使用範例
if __name__ == "__main__":
    # 海洋場景配置範例
    ocean_scene_dir = "/path/to/ocean/scene"
    ocean_config = create_ocean_config(ocean_scene_dir)
    
    # 城市場景配置範例  
    urban_scene_dir = "/path/to/urban/scene"
    urban_config = create_urban_config(urban_scene_dir)
    
    print("配置範例已創建")
    print(f"海洋場景配置 - 瓦片大小: {ocean_config['tile_size']}m, 解析度: {ocean_config['resolution']}px")
    print(f"城市場景配置 - 瓦片大小: {urban_config['tile_size']}m, 解析度: {urban_config['resolution']}px")