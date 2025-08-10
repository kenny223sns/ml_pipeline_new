"""
U-Net 訓練模組

提供 1st U-Net (等向性預測) 和 2nd U-Net (稀疏重建) 的訓練功能。
"""

import torch
import torch.nn.functional as F
from torch import optim
import numpy as np
import os
import sys
from pathlib import Path
import logging
import matplotlib.pyplot as plt
from typing import Dict, Optional, Tuple

# 添加本地 scene_generation 到路徑
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from scene_generation.unet.unet_model_rt import UNet
except ImportError as e:
    logging.error(f"無法導入 UNet: {e}")
    logging.error(f"項目根目錄: {project_root}")
    logging.error(f"Python 路徑: {sys.path[:3]}")
    UNet = None


class UNetTrainer:
    """U-Net 訓練器"""
    
    def __init__(self, scene_dir: str, config: dict):
        """
        初始化訓練器
        
        Args:
            scene_dir: 場景目錄路徑
            config: 訓練配置字典
        """
        self.scene_dir = Path(scene_dir)
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 設置設備
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"使用設備: {self.device}")
        
        if UNet is None:
            raise ImportError("無法導入 UNet 模型")
    
    def aug8(self, tensor):
        """
        8倍資料增強：旋轉和翻轉
        
        Args:
            tensor: 輸入張量
            
        Returns:
            增強後的張量
        """
        # 隨機旋轉 (0, 90, 180, 270度)
        k = np.random.randint(0, 4)
        tensor = torch.rot90(tensor, k, (2, 3))
        
        # 隨機水平翻轉
        if np.random.rand() < 0.5:
            tensor = torch.flip(tensor, (2,))
        
        # 隨機垂直翻轉
        if np.random.rand() < 0.5:
            tensor = torch.flip(tensor, (3,))
        
        return tensor
    
    def train_first_unet(self, inputs_1st: np.ndarray, target_1st: np.ndarray) -> Dict:
        """
        訓練第一階段 U-Net (等向性預測)
        
        Args:
            inputs_1st: 輸入數據 (3, H, W) - 建物+TX+UMa
            target_1st: 目標數據 (1, H, W) - RSRP GT
            
        Returns:
            訓練結果字典
        """
        self.logger.info("開始訓練 1st U-Net (等向性預測)...")
        
        # 建立模型
        config_1st = self.config.get('first_unet', {})
        net1 = UNet(n_channels=3, n_classes=1, bilinear=False, pathloss=True).to(self.device)
        
        # 準備數據
        x = torch.from_numpy(inputs_1st[None]).to(self.device)  # (1, 3, H, W)
        y = torch.from_numpy(target_1st[None]).to(self.device)  # (1, 1, H, W)
        
        # 優化器
        lr = config_1st.get('learning_rate', 1e-3)
        weight_decay = config_1st.get('weight_decay', 1e-4)
        opt = optim.AdamW(net1.parameters(), lr=lr, weight_decay=weight_decay)
        
        self.logger.info(f"模型參數量: {sum(p.numel() for p in net1.parameters()):,}")
        
        # 訓練循環
        epochs = config_1st.get('epochs', 200)
        net1.train()
        train_losses = []
        train_rmses = []
        
        for ep in range(epochs):
            # 資料增強
            xb = self.aug8(x)
            yb = self.aug8(y)
            
            # 前向傳播
            opt.zero_grad()
            pred = net1(xb)
            loss = F.mse_loss(pred, yb)
            
            # 反向傳播
            loss.backward()
            opt.step()
            
            train_losses.append(loss.item())
            
            # 定期評估
            if (ep + 1) % 20 == 0:
                with torch.no_grad():
                    net1.eval()
                    pred_clean = net1(x)
                    rmse = torch.sqrt(F.mse_loss(pred_clean, y)).item()
                    train_rmses.append(rmse)
                    self.logger.info(f"[1st] Epoch {ep+1:03d}  Loss={loss.item():.4f}  RMSE={rmse:.3f} dB")
                    net1.train()
        
        # 生成最終預測
        net1.eval()
        with torch.no_grad():
            s1_pred = net1(x).cpu().numpy()[0, 0]
        
        # 保存模型
        model_path = self.scene_dir / "1st_unet_weights.pth"
        torch.save(net1.state_dict(), model_path)
        np.save(self.scene_dir / "S1_pred.npy", s1_pred)
        
        self.logger.info(f"1st U-Net 訓練完成，RMSE: {train_rmses[-1]:.3f} dB")
        self.logger.info(f"模型保存至: {model_path}")
        
        return {
            'model': net1,
            'prediction': s1_pred,
            'train_losses': train_losses,
            'train_rmses': train_rmses,
            'final_rmse': train_rmses[-1] if train_rmses else float('inf')
        }
    
    def laplacian_loss(self, pred):
        """
        拉普拉斯平滑損失，鼓勵空間連續性
        
        Args:
            pred: 預測張量
            
        Returns:
            平滑損失
        """
        k = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32, device=pred.device)
        k = k.view(1, 1, 3, 3).repeat(pred.size(1), 1, 1, 1)
        return (F.conv2d(pred, k, padding=1, groups=pred.size(1))**2).mean()
    
    def train_second_unet(self, inputs_2nd_base: np.ndarray, s1_pred: np.ndarray, 
                         target_2nd: np.ndarray, measurement_mask: np.ndarray) -> Dict:
        """
        訓練第二階段 U-Net (稀疏重建)
        
        Args:
            inputs_2nd_base: 基礎輸入 (5, H, W) - 建物+TX+UMa+稀疏量測+遮罩
            s1_pred: 1st U-Net 預測結果 (H, W)
            target_2nd: 目標數據 (H, W) - RSRP GT
            measurement_mask: 量測遮罩 (H, W)
            
        Returns:
            訓練結果字典
        """
        self.logger.info("開始訓練 2nd U-Net (稀疏重建)...")
        
        # 組合完整輸入 (加入 1st U-Net 輸出)
        inputs_2nd = np.concatenate([
            inputs_2nd_base,  # (5, H, W)
            s1_pred[None]     # (1, H, W)
        ], axis=0)  # (6, H, W)
        
        # 建立模型
        config_2nd = self.config.get('second_unet', {})
        net2 = UNet(n_channels=6, n_classes=1, bilinear=False, pathloss=False).to(self.device)
        
        # 準備數據
        x2 = torch.from_numpy(inputs_2nd[None]).to(self.device)  # (1, 6, H, W)
        y2 = torch.from_numpy(target_2nd[None, None]).to(self.device)  # (1, 1, H, W)
        M_torch = torch.from_numpy(measurement_mask[None, None]).to(self.device)  # (1, 1, H, W)
        
        # 優化器
        lr = config_2nd.get('learning_rate', 5e-4)
        weight_decay = config_2nd.get('weight_decay', 1e-4)
        opt2 = optim.AdamW(net2.parameters(), lr=lr, weight_decay=weight_decay)
        
        self.logger.info(f"2nd U-Net 參數量: {sum(p.numel() for p in net2.parameters()):,}")
        
        # 訓練循環
        epochs = config_2nd.get('epochs', 200)
        net2.train()
        train_losses_2nd = []
        train_rmses_2nd = []
        
        # 損失權重
        w_full = config_2nd.get('weight_full', 0.5)
        w_sparse = config_2nd.get('weight_sparse', 0.5)
        w_smooth = config_2nd.get('weight_smooth', 1e-3)
        
        for ep in range(epochs):
            # 資料增強
            xb = self.aug8(x2)
            yb = self.aug8(y2)
            Mb = self.aug8(M_torch)
            
            # 前向傳播
            opt2.zero_grad()
            pred = net2(xb)
            
            # 複合損失
            L_full = F.mse_loss(pred, yb)  # 全圖損失
            
            # 稀疏點損失
            if (Mb > 0.5).any():
                L_sparse = F.mse_loss(pred[Mb > 0.5], yb[Mb > 0.5])
            else:
                L_sparse = 0.0
            
            L_smooth = self.laplacian_loss(pred)  # 平滑損失
            
            # 組合損失
            loss = w_full * L_full + w_sparse * L_sparse + w_smooth * L_smooth
            
            # 反向傳播
            loss.backward()
            opt2.step()
            
            train_losses_2nd.append(loss.item())
            
            # 定期評估
            if (ep + 1) % 20 == 0:
                with torch.no_grad():
                    net2.eval()
                    pred_clean = net2(x2)
                    rmse = torch.sqrt(F.mse_loss(pred_clean, y2)).item()
                    train_rmses_2nd.append(rmse)
                    self.logger.info(f"[2nd] Epoch {ep+1:03d}  Loss={loss.item():.4f}  RMSE={rmse:.3f} dB")
                    net2.train()
        
        # 生成最終預測
        net2.eval()
        with torch.no_grad():
            s2_pred = net2(x2).cpu().numpy()[0, 0]
        
        # 保存模型
        model_path = self.scene_dir / "2nd_unet_weights.pth"
        torch.save(net2.state_dict(), model_path)
        np.save(self.scene_dir / "S2_pred.npy", s2_pred)
        np.save(self.scene_dir / "inputs_2nd.npy", inputs_2nd)
        
        self.logger.info(f"2nd U-Net 訓練完成，RMSE: {train_rmses_2nd[-1]:.3f} dB")
        self.logger.info(f"模型保存至: {model_path}")
        
        return {
            'model': net2,
            'prediction': s2_pred,
            'train_losses': train_losses_2nd,
            'train_rmses': train_rmses_2nd,
            'final_rmse': train_rmses_2nd[-1] if train_rmses_2nd else float('inf'),
            'inputs_2nd': inputs_2nd
        }
    
    def visualize_training(self, result_1st: Dict, result_2nd: Dict, save_path: Optional[str] = None):
        """
        可視化訓練過程
        
        Args:
            result_1st: 1st U-Net 訓練結果
            result_2nd: 2nd U-Net 訓練結果
            save_path: 保存路徑（可選）
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 損失曲線比較
        axes[0].plot(result_1st['train_losses'], label='1st U-Net', alpha=0.7)
        axes[0].plot(result_2nd['train_losses'], label='2nd U-Net', alpha=0.7)
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('MSE Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # RMSE 比較
        epoch_points = np.arange(20, len(result_1st['train_rmses']) * 20 + 1, 20)
        axes[1].plot(epoch_points, result_1st['train_rmses'], 'o-', 
                    label='1st U-Net', color='blue')
        axes[1].plot(epoch_points, result_2nd['train_rmses'], 's-', 
                    label='2nd U-Net', color='red')
        axes[1].set_title('RMSE Comparison')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('RMSE (dB)')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            self.logger.info(f"訓練過程圖已保存: {save_path}")
        
        plt.show()
    
    def train_full_pipeline(self, data_dict: Dict) -> Dict:
        """
        執行完整的訓練流程
        
        Args:
            data_dict: 數據字典（來自 DataProcessor）
            
        Returns:
            完整的訓練結果
        """
        self.logger.info("開始執行完整訓練流程...")
        
        # 1st U-Net 訓練
        result_1st = self.train_first_unet(
            data_dict['inputs_1st'], 
            data_dict['target_1st']
        )
        
        # 2nd U-Net 訓練
        result_2nd = self.train_second_unet(
            data_dict['inputs_2nd_base'],
            result_1st['prediction'],
            data_dict['ground_truth'],
            data_dict['measurement_mask']
        )
        
        # 可視化訓練過程
        viz_path = self.scene_dir / "training_progress.png"
        self.visualize_training(result_1st, result_2nd, str(viz_path))
        
        # 組合結果
        full_results = {
            'first_unet': result_1st,
            'second_unet': result_2nd,
            'improvement_rmse': result_1st['final_rmse'] - result_2nd['final_rmse'],
            'improvement_percent': (result_1st['final_rmse'] - result_2nd['final_rmse']) / result_1st['final_rmse'] * 100
        }
        
        self.logger.info(f"訓練完成！")
        self.logger.info(f"1st U-Net RMSE: {result_1st['final_rmse']:.3f} dB")
        self.logger.info(f"2nd U-Net RMSE: {result_2nd['final_rmse']:.3f} dB")
        self.logger.info(f"改善: {full_results['improvement_rmse']:.3f} dB ({full_results['improvement_percent']:.1f}%)")
        
        return full_results


def create_default_training_config():
    """創建默認的訓練配置"""
    return {
        'first_unet': {
            'epochs': 200,
            'learning_rate': 1e-3,
            'weight_decay': 1e-4
        },
        'second_unet': {
            'epochs': 200,
            'learning_rate': 5e-4,
            'weight_decay': 1e-4,
            'weight_full': 0.5,
            'weight_sparse': 0.5,
            'weight_smooth': 1e-3
        }
    }