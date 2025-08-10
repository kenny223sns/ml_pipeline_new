# 🎯 Geo2SigMap 訓練資料詳細分析

## 📊 **Sionna RT Ground Truth 產生流程**

### 🔧 **完整工作流程**

#### **1. 輸入資料**
```
場景目錄: examples/scenes/25.048564746968957_121.51445267787273/
├── scene.xml                    # Mitsuba 場景配置（207個 3D mesh）
├── 2D_Building_Height_Map.npy   # 512×512 建築物高度圖 (0-244m)
├── 2D_Water_Mask.npy            # 水體遮罩 (本場景無水體)
└── mesh/                        # 206個建築物 + 1個地面 PLY 文件
```

#### **2. Sionna RT 射線追蹤**
```python
# 配置參數
frequency: 3.65 GHz (CBRS band)
tx_position: [0, 0, 100]        # 100米高度
samples_per_tx: 100,000         # 射線追蹤樣本數
cell_size: 32×32 meters/pixel   # 空間解析度
coverage_area: 4096×4096 meters # 總覆蓋面積
output_resolution: 128×128      # 輸出像素

# 射線追蹤配置
max_depth: 5                    # 最大反射/繞射次數
diffuse_reflection: True        # 漫反射
refraction: False              # 無折射
```

#### **3. GT 資料輸出**
```
✅ 成功產生的檔案:
├── S_full.npy           # RSRP Ground Truth (128×128, -60.0~-22.5 dBm)
├── PG_dB.npy            # Path Gain dB (-120.0~-82.5 dB)  
├── PG_linear.npy        # Path Gain 線性尺度
├── tx_center_metadata.json  # 完整配置參數
└── gt_visualization_tx_center.png  # 可視化結果
```

---

## 🎯 **Ground Truth 品質分析**

### **RSRP 統計數據**
- **解析度**: 128×128 像素
- **空間範圍**: 4096×4096 米 (32米/像素)
- **RSRP 範圍**: -60.0 ~ -22.5 dBm
- **平均 RSRP**: -53.9 ± 9.1 dBm
- **檔案大小**: 64 KB per sample

### **物理意義驗證**
```
✅ RSRP 範圍合理 (-60 ~ -22 dBm):
   - 近距離 LoS: -22 dBm (強信號)
   - 遠距離 NLoS: -60 dBm (弱信號) 
   - 標準差 9.1 dB 反映建築物遮擋效應

✅ Path Gain 範圍 (-120 ~ -82.5 dB):
   - 符合 3.65 GHz 在城市環境的預期
   - 建築物陰影區域產生 30+ dB 額外損失
```

---

## 📋 **訓練資料需求與策略**

### **單樣本構成**
```python
# 輸入 (Input Channels)
X = {
    'building_height': 128×128,    # 建築物高度圖 (resize from 512×512)
    'tx_position': 128×128,        # TX 位置 (sparse, 幾個像素非零)  
    'uma_pathloss': 128×128        # 3GPP UMa 先驗模型
}

# 輸出 (Ground Truth)
Y = {
    'rsrp': 128×128               # Sionna RT 計算的精確 RSRP
}

# 總資料量: ~768 KB per sample (3×128×128×4bytes)
```

### **大規模訓練建議**
```
🎯 資料集規模:
├── 最少需求: 5,000-10,000 樣本 (~4-8 GB)
├── 建議規模: 50,000 樣本 (~40 GB)
└── 論文規模: 130,000 樣本 (~100 GB)

🎯 資料多樣化策略:
├── 多 TX 位置: 不同高度 (50-200m)、方位角
├── 多頻段: 700MHz, 2.1GHz, 3.5GHz, 28GHz  
├── 多場景: 不同城市、建築密度、地形
└── 資料增強: 旋轉、翻轉、噪聲注入
```

---

## 🚀 **使用 GT 資料進行訓練**

### **快速產生更多 GT 樣本**
```bash
# 產生不同 TX 配置的樣本
python generate_gt_data.py --tx-id 0 --samples 1000000  # 中心位置
python generate_gt_data.py --tx-id 1 --samples 1000000  # 北側位置  
python generate_gt_data.py --tx-id 2 --samples 1000000  # 東側位置

# 或批量產生
for i in {0..2}; do
    python generate_gt_data.py --tx-id $i --samples 500000
done
```

### **重新訓練優化版 Pipeline**
```bash
# 使用新的 Sionna GT 資料重新訓練
python test_optimized_pipeline.py --mode zscore --epochs1 50 --epochs2 50
```

---

## 📊 **GT 品質 vs 現有資料對比**

### **Sionna RT (真實物理模擬)**
```
✅ 優點:
├── 精確的多路徑傳播建模
├── 真實的建築物遮擋效應
├── 考慮材質反射特性
├── 頻率相依的傳播特性
└── 空間相關性強

⚠️ 計算成本:
├── 每樣本 ~1 分鐘 (100k samples)
├── 需要 GPU 加速
└── 記憶體需求較高
```

### **3GPP UMa 模型 (簡化經驗模型)**  
```
⚠️ 限制:
├── 統計平均，無精細空間變化
├── 不考慮具體建築物形狀
├── 簡化的陰影衰落模型
└── 頻率參數化不夠精確

✅ 優點:
├── 計算快速 (~秒級)
├── 廣泛驗證和標準化
└── 適合大規模部署
```

---

## 🎯 **預期訓練改善效果**

基於新的 Sionna GT 資料，預期可以達到：

```
🏆 目標 RMSE: 5-8 dB
├── Stage 1: 從 63.5 → 8-10 dB  
└── Stage 2: 從 43.5 → 5-8 dB

🔑 關鍵改善:
├── GT 資料物理精度更高
├── 空間相關性更強
├── 建築物遮擋效應更準確
└── 多路徑傳播建模更完整
```

---

## 📁 **生成的文件說明**

### **主要 GT 文件**
```
S_full.npy          # 主要 Ground Truth (RSRP)
├── 尺寸: 128×128
├── 單位: dBm  
├── 範圍: -60 ~ -22.5 dBm
└── 用途: 訓練目標 Y

PG_dB.npy           # Path Gain (dB scale)
├── 尺寸: 128×128
├── 單位: dB
├── 範圍: -120 ~ -82.5 dB  
└── 用途: 分析和驗證

tx_center_metadata.json  # 完整配置記錄
├── TX 配置參數
├── 射線追蹤設置
├── Link budget 參數
└── 統計數據
```

### **可視化文件**
```
gt_visualization_tx_center.png
├── 建築物高度圖 + TX 位置
├── Path Gain 分佈圖
├── RSRP Ground Truth 圖
└── RSRP 數值分佈直方圖
```

---

## 🎉 **結論與建議**

### **✅ 成功完成**
1. **Sionna RT 工作流程建立** - 完整的射線追蹤 → RSRP 轉換
2. **高品質 GT 資料產生** - 物理精確的 128×128 覆蓋圖 
3. **自動化產生腳本** - 支援多 TX 配置和批量處理
4. **品質驗證和可視化** - 確保資料合理性

### **🚀 下一步行動**
1. **產生更多樣本** - 建議至少 1000+ 個不同 TX 配置
2. **重新訓練模型** - 使用新 GT 資料替代 UMa 近似
3. **性能驗證** - 預期 RMSE 改善到 5-8 dB 水準
4. **多場景擴展** - 針對其他城市場景重複流程

---

**🔧 生成指令回顧:**
```bash
# 分析現有場景
python analyze_training_data.py

# 產生 GT 資料  
python generate_gt_data.py --tx-id 0 --samples 100000

# 檢查結果品質
cd examples/scenes/25.048564746968957_121.51445267787273
ls -la *.npy *.json *.png
```