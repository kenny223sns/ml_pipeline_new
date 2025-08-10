# 導入路徑修正指南

## 🔧 問題描述

您將 UNet 模組從原位置搬移到新位置：
- **原位置**: `/home/kenny/UAV_CSI/project_test/geo2sigmap/`
- **新位置**: `/home/kenny/UAV_CSI/project_test/ml_pipeline/scene_generation/unet/`

這導致了導入錯誤：
```
ERROR:root:無法導入 UNet: No module named 'scene_generation.unet'
```

## 📁 正確的檔案結構

請確認您的檔案結構如下：
```
ml_pipeline/
├── modules/
│   ├── __init__.py
│   ├── sionna_gt.py
│   ├── data_processor.py    # 需要更新
│   ├── trainer.py           # 需要更新
│   └── evaluator.py
├── scene_generation/         # 新位置
│   ├── __init__.py
│   ├── empirical_pathloss_model.py
│   └── unet/
│       ├── __init__.py
│       ├── unet_model_rt.py
│       └── unet_parts.py
├── examples/
│   └── scenes/
│       └── 25.048564746968957_121.51445267787273/
├── run_improved_pipeline.py
├── fix_imports.py           # 快速修正腳本
└── test_imports.py          # 測試腳本
```

## 🚀 快速修正方案

### 方案 1：使用自動修正腳本（推薦）

1. **保存修正腳本**
   將我提供的 `fix_imports.py` 保存到 ml_pipeline 目錄

2. **執行修正腳本**
   ```bash
   cd /home/kenny/UAV_CSI/project_test/ml_pipeline
   python fix_imports.py
   ```

3. **測試導入**
   ```bash
   python test_imports.py
   ```

4. **運行改進的 pipeline**
   ```bash
   python run_improved_pipeline.py \
       --scene_dir examples/scenes/25.048564746968957_121.51445267787273 \
       --config_type urban_512_improved
   ```

### 方案 2：手動更新檔案

如果自動腳本失敗，請手動更新以下檔案：

#### 1. 更新 `modules/trainer.py`

找到導入部分（約第 13-25 行），替換為：
```python
# 添加專案路徑
project_root = Path(__file__).parent.parent  # ml_pipeline 目錄
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 嘗試從新位置導入 UNet
try:
    from scene_generation.unet.unet_model_rt import UNet
    logging.info(f"成功從 scene_generation.unet 導入 UNet")
except ImportError as e:
    logging.error(f"無法導入 UNet: {e}")
    UNet = None
```

#### 2. 更新 `modules/data_processor.py`

找到導入部分（約第 10-20 行），替換為：
```python
# 添加專案路徑
project_root = Path(__file__).parent.parent  # ml_pipeline 目錄
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 嘗試導入 empirical_pathloss_model
try:
    from scene_generation.empirical_pathloss_model import pathloss_38901
    logging.info("成功從 scene_generation 導入 pathloss_38901")
except ImportError as e:
    logging.warning(f"無法導入 empirical_pathloss_model: {e}")
    pathloss_38901 = None
```

### 方案 3：替換完整檔案

直接使用我提供的完整修正版本：
1. 備份原始檔案
2. 用「修正的 trainer.py」替換 `modules/trainer.py`
3. 用「修正的 data_processor.py」替換 `modules/data_processor.py`

## 🔍 驗證修正

執行測試腳