import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from flow_model import MultiScaleConditionalFlow
from preprocess import EEGPreprocessor
from torch_dataset import EEG2iEEG


def train_and_evaluate(s_id,hidden_channels, n_steps_per_scale, n_scales, attn_heads):
    save_name = f"{hidden_channels}_{n_steps_per_scale}_{n_scales}_{attn_heads}"
    # 创建保存目录
    os.makedirs(f'res/{save_name}', exist_ok=True)

    # 数据路径
    data_dir = f"data_preprocessed/{s_id}"
    train_data_dir = f"{data_dir}/train"
    val_data_dir = f"{data_dir}/val"

    # 数据集与加载器
    train_dataset = EEG2iEEG(train_data_dir,full_data=False)
    val_dataset = EEG2iEEG(val_data_dir,full_data=True)
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=12, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=12, pin_memory=True)

    # 通道与序列长度
    C1 = train_dataset.ScalpEEG__channel
    C2 = train_dataset.iEEG_channel

    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 模型初始化
    model = MultiScaleConditionalFlow(
        in_channels=C1,
        out_channels=C2,
        hidden_channels=hidden_channels,
        n_steps_per_scale=n_steps_per_scale,
        n_scales=n_scales,
        attn_heads=attn_heads
    ).to(device)

    # 优化器和调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    processor = EEGPreprocessor()

    # 训练超参
    num_epochs = 500
    best_val_corr = 0
    early_stopping_patience = 10
    early_stopping_counter = 0

    # 用于保存每个epoch的指标
    epochs = []
    train_loss_list = []
    val_loss_list = []
    val_mse_list = []
    val_mae_list = []
    val_corr_list = []  # 平均样本相关

    for epoch in range(1, num_epochs + 1):
        epochs.append(epoch)
        # 训练阶段
        model.train()
        train_losses = []
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch} Train", unit="batch")
        for scalp, ieeg in train_bar:
            scalp = scalp.to(device)
            ieeg = ieeg.to(device)
            optimizer.zero_grad()
            log_prob = model(ieeg, scalp)
            loss = -log_prob.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
            train_bar.set_postfix({'avg_loss': f'{np.mean(train_losses):.4f}'})
        avg_train_loss = np.mean(train_losses)
        train_loss_list.append(avg_train_loss)

        # 验证阶段
        model.eval()
        val_losses, val_mses, val_maes = [], [], []
        sample_corrs = []
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch} Val", unit="batch")
        with torch.no_grad():
            for scalp, ieeg, ieeg_std, ieeg_mean, _, _ in val_bar:
                scalp = scalp.to(device)
                ieeg = ieeg.to(device)
                ieeg_std = ieeg_std.to(device)
                ieeg_mean = ieeg_mean.to(device)
                log_prob = model(ieeg, scalp)
                loss = -log_prob.mean()
                pred = model.sample(scalp)
                # 记录指标
                pred = pred * ieeg_std + ieeg_mean
                ieeg = ieeg * ieeg_std + ieeg_mean
                pred = [processor.filter_intracranial_signal(p.cpu().numpy()) for p in pred]
                pred = torch.tensor(pred, device=device)
                mse_batch = F.mse_loss(pred, ieeg, reduction='mean').item()
                mae_batch = F.l1_loss(pred, ieeg, reduction='mean').item()
                val_losses.append(loss.item())
                val_mses.append(mse_batch)
                val_maes.append(mae_batch)
                # 计算每个样本的相关并累积
                preds_np = pred.cpu().numpy()
                targets_np = ieeg.cpu().numpy()
                for i in range(preds_np.shape[0]):
                    x = preds_np[i].ravel()
                    y = targets_np[i].ravel()
                    if x.std() > 0 and y.std() > 0:
                        corr = np.corrcoef(x, y)[0, 1]
                        sample_corrs.append(corr)
                # 更新进度条
                val_bar.set_postfix({
                    'avg_loss': f'{np.mean(val_losses):.4f}',
                    'avg_mse': f'{np.mean(val_mses):.4f}',
                    'avg_mae': f'{np.mean(val_maes):.4f}',
                    'avg_corr': f'{np.mean(sample_corrs):.4f}' if sample_corrs else 'nan'
                })
        # 计算平均指标
        avg_val_loss = np.mean(val_losses)
        avg_mse = np.mean(val_mses)
        avg_mae = np.mean(val_maes)
        avg_corr = np.mean(sample_corrs) if sample_corrs else float('nan')

        val_loss_list.append(avg_val_loss)
        val_mse_list.append(avg_mse)
        val_mae_list.append(avg_mae)
        val_corr_list.append(avg_corr)

        # 更新学习率
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch}: Train Loss {avg_train_loss:.4f}, "
              f"Val Loss {avg_val_loss:.4f}, MSE {avg_mse:.4f}, MAE {avg_mae:.4f}, Corr {avg_corr:.4f}")

        # 保存最优模型
        if avg_corr > best_val_corr:
            best_val_corr = avg_corr
            torch.save(model.state_dict(), f'res/{save_name}/{s_id}_best_flow_model.pth')
            print(f"  Saved best model at epoch {epoch}")
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print("Training complete.")


    torch.save({
        'train_loss': train_loss_list,
        'val_loss': val_loss_list,
        'val_mse': val_mse_list,
        'val_mae': val_mae_list,
        'val_corr': val_corr_list
    }, f'res/{save_name}/{s_id}_training_metrics.pth')

    return best_val_corr


if __name__ == '__main__':
    for s_id in ["S1", "S2", "S3", "S4", "S5", "S6", "S7","S8", "S9"]:
        train_and_evaluate(
            s_id = s_id,
            hidden_channels=128,
            n_steps_per_scale=6,
            n_scales=2,
            attn_heads=8,
        )
