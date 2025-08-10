"""
改進的配置範例
整合所有優化以達到更好的 RMSE
"""

def create_improved_urban_config(scene_dir: str):
    """
    創建改進的都市場景配置（512m x 512m）
    目標：RMSE < 10 dB
    
    Args:
        scene_dir: 場景目錄路徑
        
    Returns:
        完整配置字典
    """
    tile_size = 512
    resolution = 128
    
    return {
        'scene_dir': scene_dir,
        'tile_size': tile_size,
        'resolution': resolution,
        
        # Sionna GT 生成配置（改進）
        'sionna': {
            'frequency': 3.65e9,
            'transmitter': {
                'position': [0, 0, 30],  # 降低到 30m 高度（更符合實際基站）
                'orientation': [-1 * (210 - 90) / 180 * 3.14159, 0, 0]
            },
            'radio_map': {
                'max_depth': 5,
                'samples_per_tx': 10**6,  # 減少到 1M 以加快速度
                'tile_size': tile_size,   # 明確指定
                'resolution': resolution,  # 明確指定
                'center': [0, 0, 1.5],
                'orientation': [0, 0, 0]
            },
            'link_budget': {
                'ptx_dbm': 20.0,      # 20 dBm (100 mW) - 更合理的功率
                'gtx_db': 10.0,       # 10 dB 天線增益
                'grx_db': 0.0,        # 0 dB 接收增益（手機）
                'insertion_loss_db': 2.0  # 2 dB 插入損耗
            }
        },
        
        # 資料預處理配置（改進）
        'data_processing': {
            'uma_prior': {
                'frequency': 3.65,     # GHz
                'h_bs': 30,           # 匹配發射機高度
                'h_ut': 1.5           # 用戶設備高度
            },
            'sparse_measurements': {
                'n_samples': 164,     # 約 1% 的像素 (128*128*0.01)
            },
            'sparse_seed': 42
        },
        
        # 訓練配置（改進）
        'training': {
            'first_unet': {
                'epochs': 300,        # 增加訓練輪數
                'learning_rate': 3e-4,
                'weight_decay': 1e-5
            },
            'second_unet': {
                'epochs': 300,
                'learning_rate': 1e-4,
                'weight_decay': 1e-5,
                'weight_outdoor': 1.0,
                'weight_sparse': 3.0   # 增加稀疏點權重
            },
            'pretrained_weights': {
                # 如果有 Geo2SigMap 預訓練權重，請在此指定路徑
                'first_unet': '',     # 例如: '/path/to/first_unet_pretrained.pth'
                'second_unet': ''     # 例如: '/path/to/second_unet_pretrained.pth'
            }
        },
        
        # 評估配置
        'evaluation': {
            'percentile_range': [5, 95],
            'error_range': [-10, 10],
            'generate_report': True,
            'save_visualizations': True,
            'outdoor_only': True      # 只評估戶外區域
        },
        
        # 流程控制
        'pipeline': {
            'generate_gt': True,
            'process_data': True,
            'train_models': True,
            'evaluate_results': True
        }
    }


def create_improved_ocean_config(scene_dir: str):
    """
    創建改進的海洋場景配置（4096m x 4096m）
    適用於低建築密度、大範圍覆蓋
    
    Args:
        scene_dir: 場景目錄路徑
        
    Returns:
        完整配置字典
    """
    tile_size = 4096
    resolution = 128
    
    config = create_improved_urban_config(scene_dir)
    
    # 修改海洋場景特定參數
    config['tile_size'] = tile_size
    config['resolution'] = resolution
    
    # 調整 Sionna 配置
    config['sionna']['transmitter']['position'] = [0, 0, 50]  # 海洋場景可能需要更高的天線
    config['sionna']['radio_map']['tile_size'] = tile_size
    config['sionna']['radio_map']['samples_per_tx'] = 5 * 10**5  # 大場景減少採樣
    config['sionna']['link_budget']['ptx_dbm'] = 30.0  # 可能需要更高功率
    config['sionna']['link_budget']['gtx_db'] = 15.0    # 更高增益
    
    # 調整 UMa 參數
    config['data_processing']['uma_prior']['h_bs'] = 50
    
    return config


def create_custom_config(scene_dir: str, tile_size: int = 512, resolution: int = 128):
    """
    創建自定義配置
    
    Args:
        scene_dir: 場景目錄路徑
        tile_size: 場景大小（米）
        resolution: 解析度（像素）
        
    Returns:
        完整配置字典
    """
    config = create_improved_urban_config(scene_dir)
    
    config['tile_size'] = tile_size
    config['resolution'] = resolution
    
    # 根據場景大小調整參數
    if tile_size > 1000:
        # 大場景調整
        config['sionna']['radio_map']['samples_per_tx'] = 5 * 10**5
        config['sionna']['link_budget']['ptx_dbm'] = 25.0
        config['sionna']['transmitter']['position'][2] = 40  # 提高天線高度
    
    # 調整 RadioMap 參數
    config['sionna']['radio_map']['tile_size'] = tile_size
    config['sionna']['radio_map']['resolution'] = resolution
    
    # 調整稀疏採樣數（約 1% 的像素）
    total_pixels = resolution * resolution
    config['data_processing']['sparse_measurements']['n_samples'] = min(200, int(total_pixels * 0.01))
    
    return config


# 保留原始配置以便向後兼容
def create_config(scene_dir: str, tile_size: int = 512, resolution: int = 128):
    """向後兼容的配置函數"""
    return create_custom_config(scene_dir, tile_size, resolution)


def create_urban_config(scene_dir: str):
    """向後兼容的都市配置"""
    return create_improved_urban_config(scene_dir)


def create_ocean_config(scene_dir: str):
    """向後兼容的海洋配置"""
    return create_improved_ocean_config(scene_dir)


# 最佳實踐配置建議
BEST_PRACTICES = """
最佳實踐建議：

1. 預訓練權重：
   - 盡可能使用 Geo2SigMap 提供的預訓練權重
   - 如果沒有，考慮先在多個合成場景上預訓練

2. 數據增強：
   - 使用 8 倍增強（旋轉 + 翻轉）
   - 考慮增加噪聲注入以提高魯棒性

3. 超參數調整：
   - 如果 RMSE > 20 dB：檢查數據標準化和模型架構
   - 如果 RMSE 在 10-20 dB：調整學習率和訓練輪數
   - 如果 RMSE < 10 dB：微調損失權重和稀疏採樣策略

4. 評估策略：
   - 只在戶外區域計算 RMSE
   - 分別評估近場（< 100m）和遠場（> 100m）性能
   - 檢查稀疏點的預測準確度

5. 場景特定優化：
   - 高建築密度：增加訓練輪數，使用更小的學習率
   - 開闊區域：可以使用較大的學習率快速收斂
   - 複雜地形：增加稀疏採樣點數量

6. 目標 RMSE：
   - 初始目標：< 20 dB
   - 中期目標：< 10 dB
   - 最終目標：< 5 dB（接近論文水準）
"""

if __name__ == "__main__":
    print(BEST_PRACTICES)