#!/bin/bash
# 一鍵修復導入路徑問題

echo "======================================"
echo "一鍵修復 ML Pipeline 導入路徑問題"
echo "======================================"

# 設定顏色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 設定路徑
ML_PIPELINE_DIR="/home/kenny/UAV_CSI/project_test/ml_pipeline"

# 切換到正確目錄
cd "$ML_PIPELINE_DIR" || {
    echo -e "${RED}錯誤：找不到 ml_pipeline 目錄${NC}"
    exit 1
}

echo "工作目錄: $(pwd)"
echo ""

# 步驟 1：確保 __init__.py 存在
echo -e "${YELLOW}步驟 1: 檢查 __init__.py 檔案${NC}"
touch scene_generation/__init__.py 2>/dev/null && echo -e "${GREEN}✓${NC} scene_generation/__init__.py"
touch scene_generation/unet/__init__.py 2>/dev/null && echo -e "${GREEN}✓${NC} scene_generation/unet/__init__.py"
touch modules/__init__.py 2>/dev/null && echo -e "${GREEN}✓${NC} modules/__init__.py"
echo ""

# 步驟 2：備份原始檔案
echo -e "${YELLOW}步驟 2: 備份原始檔案${NC}"
if [ -f modules/trainer.py.backup ]; then
    echo "備份已存在，跳過"
else
    cp modules/trainer.py modules/trainer.py.backup 2>/dev/null && echo -e "${GREEN}✓${NC} 備份 trainer.py"
    cp modules/data_processor.py modules/data_processor.py.backup 2>/dev/null && echo -e "${GREEN}✓${NC} 備份 data_processor.py"
fi
echo ""

# 步驟 3：更新 trainer.py
echo -e "${YELLOW}步驟 3: 更新 trainer.py${NC}"
cat > /tmp/trainer_import_fix.py << 'EOF'
import sys
from pathlib import Path

trainer_path = Path("modules/trainer.py")
if trainer_path.exists():
    with open(trainer_path, 'r') as f:
        content = f.read()
    
    # 替換導入路徑
    content = content.replace(
        'project_root = Path(__file__).parent.parent.parent / "geo2sigmap" / "src"',
        'project_root = Path(__file__).parent.parent  # ml_pipeline 目錄'
    )
    
    # 確保正確的導入語句
    if 'from scene_generation.unet.unet_model_rt import UNet' not in content:
        # 找到並替換導入區塊
        import_start = content.find('import matplotlib.pyplot as plt')
        if import_start > 0:
            import_end = content.find('class UNetTrainer:', import_start)
            if import_end > import_start:
                new_import = '''import matplotlib.pyplot as plt
from typing import Dict, Optional, Tuple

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
    logging.error(f"專案根目錄: {project_root}")
    logging.error(f"Python 路徑: {sys.path}")
    UNet = None


'''
                content = content[:import_start] + new_import + content[import_end:]
    
    with open(trainer_path, 'w') as f:
        f.write(content)
    
    print("✓ trainer.py 已更新")
else:
    print("✗ 找不到 trainer.py")
EOF

python /tmp/trainer_import_fix.py
echo ""

# 步驟 4：更新 data_processor.py
echo -e "${YELLOW}步驟 4: 更新 data_processor.py${NC}"
cat > /tmp/processor_import_fix.py << 'EOF'
import sys
from pathlib import Path

processor_path = Path("modules/data_processor.py")
if processor_path.exists():
    with open(processor_path, 'r') as f:
        content = f.read()
    
    # 替換導入路徑
    content = content.replace(
        'project_root = Path(__file__).parent.parent.parent / "geo2sigmap" / "src"',
        'project_root = Path(__file__).parent.parent  # ml_pipeline 目錄'
    )
    
    # 確保正確的導入語句
    if 'from scene_generation.empirical_pathloss_model import pathloss_38901' not in content:
        # 找到並替換導入區塊
        import_start = content.find('import matplotlib.pyplot as plt')
        if import_start > 0:
            import_end = content.find('class DataProcessor:', import_start)
            if import_end > import_start:
                new_import = '''import matplotlib.pyplot as plt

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


'''
                content = content[:import_start] + new_import + content[import_end:]
    
    with open(processor_path, 'w') as f:
        f.write(content)
    
    print("✓ data_processor.py 已更新")
else:
    print("✗ 找不到 data_processor.py")
EOF

python /tmp/processor_import_fix.py
echo ""

# 步驟 5：測試導入
echo -e "${YELLOW}步驟 5: 測試導入${NC}"
python -c "
import sys
from pathlib import Path
sys.path.insert(0, '.')

success = True

try:
    from scene_generation.unet.unet_model_rt import UNet
    print('✓ UNet 導入成功')
except ImportError as e:
    print(f'✗ UNet 導入失敗: {e}')
    success = False

try:
    from scene_generation.empirical_pathloss_model import pathloss_38901
    print('✓ pathloss_38901 導入成功')
except ImportError as e:
    print(f'✗ pathloss_38901 導入失敗: {e}')
    success = False

try:
    from modules import UNetTrainer, DataProcessor
    print('✓ 模組導入成功')
except ImportError as e:
    print(f'✗ 模組導入失敗: {e}')
    success = False

if success:
    print('\n✅ 所有導入測試通過！')
else:
    print('\n❌ 部分導入失敗')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}======================================"
    echo "✅ 修復成功完成！"
    echo "======================================${NC}"
    echo ""
    echo "現在可以執行："
    echo -e "${YELLOW}python run_improved_pipeline.py \\"
    echo "    --scene_dir examples/scenes/25.048564746968957_121.51445267787273 \\"
    echo -e "    --config_type urban_512_improved${NC}"
else
    echo ""
    echo -e "${RED}======================================"
    echo "❌ 修復失敗"
    echo "======================================${NC}"
    echo ""
    echo "請檢查："
    echo "1. 檔案結構是否正確"
    echo "2. scene_generation/unet/ 目錄是否包含必要檔案"
    echo "3. Python 環境是否正確"
fi

# 清理臨時檔案
rm -f /tmp/trainer_import_fix.py /tmp/processor_import_fix.py 2>/dev/null