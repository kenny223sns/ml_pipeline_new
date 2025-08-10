#!/usr/bin/env python3
import sys
from pathlib import Path

# Add current directory to path (same as trainer.py)
project_root = Path(__file__).parent
print(f"Project root: {project_root}")
print(f"Absolute path: {project_root.resolve()}")

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

print("Python path after modification:")
for i, p in enumerate(sys.path[:5]):
    print(f"  {i}: {p}")

try:
    from scene_generation.unet.unet_model_rt import UNet
    print("✅ UNet import successful!")
    print(f"UNet class: {UNet}")
except ImportError as e:
    print(f"❌ UNet import failed: {e}")
    
    # List the scene_generation directory contents
    scene_gen_path = project_root / "scene_generation"
    if scene_gen_path.exists():
        print(f"\nContents of {scene_gen_path}:")
        for item in scene_gen_path.iterdir():
            print(f"  - {item.name}")
            
        unet_path = scene_gen_path / "unet"
        if unet_path.exists():
            print(f"\nContents of {unet_path}:")
            for item in unet_path.iterdir():
                print(f"  - {item.name}")
    else:
        print(f"❌ {scene_gen_path} does not exist")