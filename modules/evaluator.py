"""
模型評估模組

提供模型預測結果的可視化和量化評估功能。
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging
from typing import Dict, Optional, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error


class ModelEvaluator:
    """模型評估器"""
    
    def __init__(self, scene_dir: str, config: dict):
        """
        初始化評估器
        
        Args:
            scene_dir: 場景目錄路徑
            config: 評估配置字典
        """
        self.scene_dir = Path(scene_dir)
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def compute_metrics(self, truth: np.ndarray, prediction: np.ndarray, 
                       mask: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        計算預測指標
        
        Args:
            truth: Ground truth
            prediction: 預測結果
            mask: 可選遮罩，只在遮罩區域計算指標
            
        Returns:
            指標字典
        """
        if mask is not None:
            mask_indices = mask > 0.5
            if np.any(mask_indices):
                truth_masked = truth[mask_indices]
                pred_masked = prediction[mask_indices]
            else:
                truth_masked = truth.flatten()
                pred_masked = prediction.flatten()
        else:
            truth_masked = truth.flatten()
            pred_masked = prediction.flatten()
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(truth_masked, pred_masked)),
            'mae': mean_absolute_error(truth_masked, pred_masked),
            'mean_error': np.mean(pred_masked - truth_masked),
            'std_error': np.std(pred_masked - truth_masked),
            'max_error': np.max(np.abs(pred_masked - truth_masked))
        }
        
        return metrics
    
    def compare_predictions(self, ground_truth: np.ndarray, pred1: np.ndarray, 
                          pred2: np.ndarray, sparse_mask: Optional[np.ndarray] = None,
                          title1: str = "1st U-Net", title2: str = "2nd U-Net") -> Dict:
        """
        比較兩個預測結果
        
        Args:
            ground_truth: Ground truth
            pred1: 第一個預測結果
            pred2: 第二個預測結果
            sparse_mask: 稀疏量測遮罩
            title1: 第一個模型標題
            title2: 第二個模型標題
            
        Returns:
            評估結果字典
        """
        self.logger.info("開始評估模型性能...")
        
        # 計算全局指標
        metrics1_full = self.compute_metrics(ground_truth, pred1)
        metrics2_full = self.compute_metrics(ground_truth, pred2)
        
        # 計算稀疏點指標（如果有遮罩）
        metrics1_sparse = None
        metrics2_sparse = None
        if sparse_mask is not None:
            metrics1_sparse = self.compute_metrics(ground_truth, pred1, sparse_mask)
            metrics2_sparse = self.compute_metrics(ground_truth, pred2, sparse_mask)
        
        # 計算改善幅度
        rmse_improvement = metrics1_full['rmse'] - metrics2_full['rmse']
        mae_improvement = metrics1_full['mae'] - metrics2_full['mae']
        
        results = {
            'full_metrics': {
                title1: metrics1_full,
                title2: metrics2_full
            },
            'improvements': {
                'rmse': rmse_improvement,
                'mae': mae_improvement,
                'rmse_percent': rmse_improvement / metrics1_full['rmse'] * 100,
                'mae_percent': mae_improvement / metrics1_full['mae'] * 100
            }
        }
        
        if sparse_mask is not None:
            results['sparse_metrics'] = {
                title1: metrics1_sparse,
                title2: metrics2_sparse
            }
        
        # 打印結果
        self.logger.info(f"=== 全局性能指標 ===")
        self.logger.info(f"{title1} - RMSE: {metrics1_full['rmse']:.2f} dB, MAE: {metrics1_full['mae']:.2f} dB")
        self.logger.info(f"{title2} - RMSE: {metrics2_full['rmse']:.2f} dB, MAE: {metrics2_full['mae']:.2f} dB")
        self.logger.info(f"改善 - RMSE: {rmse_improvement:.2f} dB ({rmse_improvement/metrics1_full['rmse']*100:.1f}%)")
        self.logger.info(f"改善 - MAE:  {mae_improvement:.2f} dB ({mae_improvement/metrics1_full['mae']*100:.1f}%)")
        
        if sparse_mask is not None:
            self.logger.info(f"=== 稀疏點性能指標 ===")
            self.logger.info(f"{title1} (稀疏) - RMSE: {metrics1_sparse['rmse']:.2f} dB, MAE: {metrics1_sparse['mae']:.2f} dB")
            self.logger.info(f"{title2} (稀疏) - RMSE: {metrics2_sparse['rmse']:.2f} dB, MAE: {metrics2_sparse['mae']:.2f} dB")
        
        return results
    
    def visualize_comparison(self, ground_truth: np.ndarray, pred1: np.ndarray, 
                           pred2: np.ndarray, sparse_measurements: Optional[np.ndarray] = None,
                           title1: str = "1st U-Net", title2: str = "2nd U-Net",
                           save_path: Optional[str] = None) -> None:
        """
        可視化比較結果
        
        Args:
            ground_truth: Ground truth
            pred1: 第一個預測結果
            pred2: 第二個預測結果
            sparse_measurements: 稀疏量測（可選）
            title1: 第一個模型標題
            title2: 第二個模型標題
            save_path: 保存路徑（可選）
        """
        # 計算動態範圍
        vmin, vmax = np.percentile(ground_truth, [5, 95])
        
        # 創建圖形
        if sparse_measurements is not None:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        else:
            fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        
        # 第一排：預測結果
        im1 = axes[0,0].imshow(ground_truth, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[0,0].set_title("Ground Truth (RSRP dBm)")
        plt.colorbar(im1, ax=axes[0,0], shrink=0.8)
        
        im2 = axes[0,1].imshow(pred1, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[0,1].set_title(title1)
        plt.colorbar(im2, ax=axes[0,1], shrink=0.8)
        
        im3 = axes[0,2].imshow(pred2, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[0,2].set_title(title2)
        plt.colorbar(im3, ax=axes[0,2], shrink=0.8)
        
        if sparse_measurements is not None:
            # 稀疏量測
            sparse_vis = np.where(sparse_measurements != 0, sparse_measurements, np.nan)
            im4 = axes[0,3].imshow(ground_truth, cmap="viridis", vmin=vmin, vmax=vmax, alpha=0.3)
            axes[0,3].scatter(*np.where(sparse_measurements != 0)[::-1], 
                            c=sparse_measurements[sparse_measurements != 0], 
                            cmap="viridis", s=10, vmin=vmin, vmax=vmax)
            axes[0,3].set_title(f"Sparse Measurements\n({np.sum(sparse_measurements != 0)} points)")

        # 第二排：誤差圖
        error1 = pred1 - ground_truth
        error2 = pred2 - ground_truth
        
        im5 = axes[1,0].imshow(error1, cmap="viridis", vmin=-10, vmax=10)
        axes[1,0].set_title(f"{title1} Error (±10 dB)")
        plt.colorbar(im5, ax=axes[1,0], shrink=0.8)
        
        im6 = axes[1,1].imshow(error2, cmap="viridis", vmin=-10, vmax=10)
        axes[1,1].set_title(f"{title2} Error (±10 dB)")
        plt.colorbar(im6, ax=axes[1,1], shrink=0.8)
        
        # 誤差直方圖
        if sparse_measurements is not None:
            hist_ax = axes[1,2]
        else:
            hist_ax = axes[1,2]
        
        hist_ax.hist(error1.flatten(), bins=50, alpha=0.7, label=title1, color='blue', density=True)
        hist_ax.hist(error2.flatten(), bins=50, alpha=0.7, label=title2, color='red', density=True)
        hist_ax.set_title('Error Distribution')
        hist_ax.set_xlabel('Error (dB)')
        hist_ax.set_ylabel('Density')
        hist_ax.legend()
        hist_ax.grid(True, alpha=0.3)
        
        if sparse_measurements is not None:
            # 改善圖
            improvement = error1**2 - error2**2  # MSE 改善
            im7 = axes[1,3].imshow(improvement, cmap="viridis", vmin=-50, vmax=50)
            axes[1,3].set_title("MSE Improvement\n(Blue = Better 2nd U-Net)")
            plt.colorbar(im7, ax=axes[1,3], shrink=0.8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"比較圖已保存: {save_path}")
        
        plt.show()
    
    def create_detailed_report(self, evaluation_results: Dict, training_results: Dict,
                             save_path: Optional[str] = None) -> str:
        """
        創建詳細的評估報告
        
        Args:
            evaluation_results: 評估結果
            training_results: 訓練結果
            save_path: 報告保存路徑（可選）
            
        Returns:
            報告文本
        """
        report_lines = [
            "# 機器學習信號覆蓋預測評估報告",
            "="*50,
            "",
            "## 模型配置",
            f"- 場景目錄: {self.scene_dir}",
            f"- 1st U-Net 訓練輪數: {len(training_results['first_unet']['train_losses'])}",
            f"- 2nd U-Net 訓練輪數: {len(training_results['second_unet']['train_losses'])}",
            "",
            "## 性能指標",
            "### 全局指標",
        ]
        
        full_metrics = evaluation_results['full_metrics']
        for model_name, metrics in full_metrics.items():
            report_lines.extend([
                f"**{model_name}:**",
                f"- RMSE: {metrics['rmse']:.3f} dB",
                f"- MAE: {metrics['mae']:.3f} dB",
                f"- Mean Error: {metrics['mean_error']:.3f} dB",
                f"- Std Error: {metrics['std_error']:.3f} dB",
                f"- Max Error: {metrics['max_error']:.3f} dB",
                ""
            ])
        
        # 改善指標
        improvements = evaluation_results['improvements']
        report_lines.extend([
            "### 改善指標",
            f"- RMSE 改善: {improvements['rmse']:.3f} dB ({improvements['rmse_percent']:.1f}%)",
            f"- MAE 改善: {improvements['mae']:.3f} dB ({improvements['mae_percent']:.1f}%)",
            ""
        ])
        
        # 稀疏點指標（如果有）
        if 'sparse_metrics' in evaluation_results:
            report_lines.extend(["### 稀疏量測點指標"])
            sparse_metrics = evaluation_results['sparse_metrics']
            for model_name, metrics in sparse_metrics.items():
                report_lines.extend([
                    f"**{model_name} (稀疏點):**",
                    f"- RMSE: {metrics['rmse']:.3f} dB",
                    f"- MAE: {metrics['mae']:.3f} dB",
                    ""
                ])
        
        # 訓練摘要
        report_lines.extend([
            "## 訓練摘要",
            f"- 1st U-Net 最終 RMSE: {training_results['first_unet']['final_rmse']:.3f} dB",
            f"- 2nd U-Net 最終 RMSE: {training_results['second_unet']['final_rmse']:.3f} dB",
            f"- 總改善: {training_results['improvement_rmse']:.3f} dB ({training_results['improvement_percent']:.1f}%)",
        ])
        
        report_text = "\n".join(report_lines)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            self.logger.info(f"評估報告已保存: {save_path}")
        
        return report_text
    
    def evaluate_full_pipeline(self, training_results: Dict, data_dict: Dict) -> Dict:
        """
        評估完整的訓練流程
        
        Args:
            training_results: 訓練結果
            data_dict: 數據字典
            
        Returns:
            完整評估結果
        """
        self.logger.info("開始完整評估流程...")
        
        # 載入預測結果
        ground_truth = data_dict['ground_truth']
        pred1 = training_results['first_unet']['prediction']
        pred2 = training_results['second_unet']['prediction']
        sparse_measurements = data_dict.get('sparse_measurements')
        sparse_mask = data_dict.get('measurement_mask')
        
        # 比較預測結果
        comparison_results = self.compare_predictions(
            ground_truth, pred1, pred2, sparse_mask,
            "1st U-Net (Isotropic)", "2nd U-Net (Sparse Refined)"
        )
        
        # 可視化比較
        viz_path = self.scene_dir / "evaluation_comparison.png"
        self.visualize_comparison(
            ground_truth, pred1, pred2, sparse_measurements,
            "1st U-Net (Isotropic)", "2nd U-Net (Sparse Refined)",
            str(viz_path)
        )
        
        # 生成報告
        report_path = self.scene_dir / "evaluation_report.md"
        report_text = self.create_detailed_report(
            comparison_results, training_results, str(report_path)
        )
        
        # 保存評估結果
        full_evaluation = {
            'comparison_results': comparison_results,
            'report_text': report_text,
            'visualization_path': str(viz_path),
            'report_path': str(report_path)
        }
        
        np.save(self.scene_dir / "full_evaluation_results.npy", full_evaluation)
        
        self.logger.info("評估完成！")
        
        return full_evaluation


def create_default_evaluation_config():
    """創建默認的評估配置"""
    return {
        'percentile_range': [5, 95],  # 可視化動態範圍
        'error_range': [-10, 10],     # 誤差圖範圍
        'generate_report': True,
        'save_visualizations': True
    }