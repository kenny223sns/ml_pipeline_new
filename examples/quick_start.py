#!/usr/bin/env python3
"""
快速開始範例

這個腳本展示如何快速使用 ML Pipeline 來處理您的場景。
"""

import sys
from pathlib import Path

# 添加模組路徑
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir.parent))

from modules import SionnaGTGenerator, DataProcessor, UNetTrainer, ModelEvaluator
from examples.config_example import create_ocean_config


def quick_start_example():
    """快速開始範例"""
    
    # 1. 設定場景目錄（請修改為您的實際路徑）
    scene_dir = "./scenes/24.94497_121.37491"  # 您的場景目錄
    
    print("=== ML Pipeline 快速開始 ===")
    print(f"場景目錄: {scene_dir}")
    
    # 檢查場景目錄是否存在
    scene_path = Path(scene_dir)
    if not scene_path.exists():
        print(f"❌ 場景目錄不存在: {scene_dir}")
        print("請先運行場景生成，或修改 scene_dir 變量")
        return
    
    # 檢查必要文件
    required_files = ["scene.xml", "2D_Building_Height_Map.npy"]
    missing_files = [f for f in required_files if not (scene_path / f).exists()]
    
    if missing_files:
        print(f"❌ 缺少必要文件: {', '.join(missing_files)}")
        print("請先完成場景生成步驟")
        return
    
    print("✅ 場景文件檢查通過")
    
    # 2. 創建配置（針對 4096m 海洋場景優化）
    config = create_ocean_config(scene_dir)
    print(f"✅ 配置創建完成 - 瓦片大小: {config['tile_size']}m, 解析度: {config['resolution']}px")
    
    try:
        # 3. Ground Truth 生成（如果需要）
        if not (scene_path / "S_full.npy").exists():
            print("\n=== 步驟 1: 生成 Sionna RT Ground Truth ===")
            gt_generator = SionnaGTGenerator(scene_dir, config['sionna'])
            gt_results = gt_generator.generate_and_save_gt()
            print("✅ Ground Truth 生成完成")
        else:
            print("✅ Ground Truth 已存在，跳過生成")
        
        # 4. 資料預處理
        print("\n=== 步驟 2: 資料預處理 ===")
        data_config = {**config['data_processing'], 
                      'tile_size': config['tile_size'],
                      'resolution': config['resolution']}
        
        processor = DataProcessor(scene_dir, data_config)
        data_dict = processor.process_all_data()
        
        # 顯示數據可視化
        processor.visualize_data(data_dict, str(scene_path / "data_overview.png"))
        print("✅ 資料預處理完成")
        
        # 5. 模型訓練
        print("\n=== 步驟 3: 模型訓練 ===")
        trainer = UNetTrainer(scene_dir, config['training'])
        
        print("開始 1st U-Net 訓練...")
        result_1st = trainer.train_first_unet(data_dict['inputs_1st'], data_dict['target_1st'])
        print(f"✅ 1st U-Net 完成，RMSE: {result_1st['final_rmse']:.3f} dB")
        
        print("開始 2nd U-Net 訓練...")
        result_2nd = trainer.train_second_unet(
            data_dict['inputs_2nd_base'],
            result_1st['prediction'],
            data_dict['ground_truth'],
            data_dict['measurement_mask']
        )
        print(f"✅ 2nd U-Net 完成，RMSE: {result_2nd['final_rmse']:.3f} dB")
        
        # 訓練結果摘要
        training_results = {
            'first_unet': result_1st,
            'second_unet': result_2nd
        }
        
        # 6. 模型評估
        print("\n=== 步驟 4: 模型評估 ===")
        evaluator = ModelEvaluator(scene_dir, config['evaluation'])
        evaluation_results = evaluator.evaluate_full_pipeline(training_results, data_dict)
        
        print("✅ 模型評估完成")
        
        # 7. 結果摘要
        print("\n=== 🎉 完成！結果摘要 ===")
        print(f"1st U-Net RMSE: {result_1st['final_rmse']:.3f} dB")
        print(f"2nd U-Net RMSE: {result_2nd['final_rmse']:.3f} dB")
        improvement = result_1st['final_rmse'] - result_2nd['final_rmse']
        improvement_pct = improvement / result_1st['final_rmse'] * 100
        print(f"改善: {improvement:.3f} dB ({improvement_pct:.1f}%)")
        
        print(f"\n📁 所有結果文件保存在: {scene_dir}")
        print("📊 可視化結果:")
        print(f"  - 數據概覽: {scene_dir}/data_overview.png")
        print(f"  - 訓練過程: {scene_dir}/training_progress.png")
        print(f"  - 評估比較: {scene_dir}/evaluation_comparison.png")
        print(f"  - 詳細報告: {scene_dir}/evaluation_report.md")
        
    except Exception as e:
        print(f"❌ 執行過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    quick_start_example()