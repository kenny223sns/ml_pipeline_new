# 機器學習信號覆蓋預測評估報告
==================================================

## 模型配置
- 場景目錄: /home/kenny/UAV_CSI/project_test/geo2sigmap/examples/scenes/25.048564746968957_121.51445267787273
- 1st U-Net 訓練輪數: 200
- 2nd U-Net 訓練輪數: 200

## 性能指標
### 全局指標
**1st U-Net (Isotropic):**
- RMSE: 63.513 dB
- MAE: 62.053 dB
- Mean Error: -62.053 dB
- Std Error: 13.539 dB
- Max Error: 83.742 dB

**2nd U-Net (Sparse Refined):**
- RMSE: 43.464 dB
- MAE: 40.372 dB
- Mean Error: 40.342 dB
- Std Error: 16.175 dB
- Max Error: 61.035 dB

### 改善指標
- RMSE 改善: 20.049 dB (31.6%)
- MAE 改善: 21.681 dB (34.9%)

### 稀疏量測點指標
**1st U-Net (Isotropic) (稀疏點):**
- RMSE: 62.787 dB
- MAE: 61.295 dB

**2nd U-Net (Sparse Refined) (稀疏點):**
- RMSE: 29.945 dB
- MAE: 26.643 dB

## 訓練摘要
- 1st U-Net 最終 RMSE: 63.513 dB
- 2nd U-Net 最終 RMSE: 43.464 dB
- 總改善: 20.049 dB (31.6%)