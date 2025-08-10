# 機器學習信號覆蓋預測評估報告
==================================================

## 模型配置
- 場景目錄: examples/scenes/24.944455_121.3724
- 1st U-Net 訓練輪數: 300
- 2nd U-Net 訓練輪數: 300

## 性能指標
### 全局指標
**1st U-Net (Isotropic):**
- RMSE: 18.913 dB
- MAE: 14.546 dB
- Mean Error: -12.533 dB
- Std Error: 14.164 dB
- Max Error: 40.014 dB

**2nd U-Net (Sparse Refined):**
- RMSE: 77.475 dB
- MAE: 75.832 dB
- Mean Error: 75.832 dB
- Std Error: 15.870 dB
- Max Error: 94.224 dB

### 改善指標
- RMSE 改善: -58.562 dB (-309.6%)
- MAE 改善: -61.287 dB (-421.3%)

### 稀疏量測點指標
**1st U-Net (Isotropic) (稀疏點):**
- RMSE: 19.536 dB
- MAE: 14.954 dB

**2nd U-Net (Sparse Refined) (稀疏點):**
- RMSE: 67.264 dB
- MAE: 65.448 dB

## 訓練摘要
- 1st U-Net 最終 RMSE: 18.913 dB
- 2nd U-Net 最終 RMSE: 77.475 dB
- 總改善: -58.562 dB (-309.6%)