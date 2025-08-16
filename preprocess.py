import os
import random

import nixio as nix
import numpy as np
import pywt
import torch
from tqdm import tqdm

import numpy as np
import scipy.signal as signal


class EEGPreprocessor:
    def __init__(self):
        """初始化EEG信号预处理器"""
        pass

    def filter_extracranial_signal(self, signal_data, fs=200):
        """
        处理颅外信号：
        1. 带通滤波保留0.5-60Hz核心频段
        2. 高频增强以保留0.5-200Hz信息用于预测颅内信号

        参数:
        signal_data: 原始颅外信号数据 (numpy数组)
        fs: 采样率 (Hz), 默认200Hz

        返回:
        filtered_signal: 处理后的信号
        """
        # 1. 带通滤波 (0.5-60Hz)
        nyquist = 0.5 * fs
        low, high = 0.5 / nyquist, 60 / nyquist
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_signal = signal.filtfilt(b, a, signal_data)

        # 2. 高频增强：提取60-200Hz成分并加权叠加
        high_low, high_high = 30 / nyquist, min(60 / nyquist, 0.99)
        b_high, a_high = signal.butter(4, [high_low, high_high], btype='band')
        high_freq_component = signal.filtfilt(b_high, a_high, signal_data)

        # 加权叠加高频成分（增强系数可根据需求调整）
        enhancement_factor = 0.5
        filtered_signal = filtered_signal + enhancement_factor * high_freq_component

        return filtered_signal

    def filter_intracranial_signal(self, signal_data, fs=2000):
        """
        处理颅内信号：
        1. 带通滤波保留0.5-200Hz基础频段
        2. 降采样到目标采样率(200Hz)（利用2000Hz能被200Hz整除的特性，直接抽取）

        参数:
        signal_data: 原始颅内信号数据 (numpy数组)
        fs: 原始采样率 (Hz), 默认2000Hz
        target_fs: 目标采样率 (Hz), 默认200Hz

        返回:
        downsampled_signal: 处理后的信号
        """
        # 1. 带通滤波 (0.5-200Hz)
        nyquist = 0.5 * fs
        low, high = 0.5 / nyquist, 60 / nyquist
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_signal = signal.filtfilt(b, a, signal_data)

        return filtered_signal

def wavelet_denoise_multichannel(data, wavelet='sym4', level=3, mode='soft'):
    """
    处理形状为 (n_channels, n_samples) 的多通道信号
    返回相同形状的降噪结果
    """
    # 输入验证
    assert len(data.shape) == 2, "输入必须是二维数组"
    n_channels, n_samples = data.shape

    denoised = np.zeros_like(data)

    for ch_idx in range(n_channels):
        channel_data = data[ch_idx, :]  # 获取当前通道数据

        # 小波分解
        coeffs = pywt.wavedec(channel_data, wavelet, level=level)

        # 自动阈值计算（改进的噪声估计）
        detail_coeffs = coeffs[1:]  # 排除近似系数
        sigma = np.median(np.abs(np.concatenate(detail_coeffs))) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(n_samples))

        # 分层阈值处理
        coeffs_thresh = [coeffs[0]]  # 保留近似系数
        for coeff in coeffs[1:]:
            coeffs_thresh.append(pywt.threshold(coeff, threshold, mode=mode))

        # 信号重构
        denoised_ch = pywt.waverec(coeffs_thresh, wavelet)
        # 长度校正
        denoised[ch_idx, :] = denoised_ch[:n_samples]  # 保持原始长度

    return denoised


if __name__ == "__main__":
    processor = EEGPreprocessor()

    for target_subject_id in range(1,10):
        for file_path in os.listdir('dataset/data_nix'):
            file_path = os.path.join('dataset/data_nix', file_path)
            f = nix.File.open(file_path, nix.FileMode.ReadOnly)

            block = f.blocks[0]
            num_Trial = int(f.sections["Session"]["Number of trials"])
            subject_id = int(file_path.split("Data_Subject_0")[-1][0])
            section_id = int(file_path.split("Session_0")[-1][0])

            train_idx = random.sample(range(num_Trial), int(num_Trial * 0.9))

            if subject_id != target_subject_id:
                continue

            os.makedirs(f'data_preprocessed/S{subject_id}/train', exist_ok=True)
            os.makedirs(f'data_preprocessed/S{subject_id}/val', exist_ok=True)

            for nTrial in tqdm(range(num_Trial), desc=f"Processing (Pass 1) {os.path.basename(file_path)}"):  # 第一次循环 - 预处理
                Artifact = f.sections["Session"]["Trial properties"][f"Trial_{nTrial + 1:02d}"]["Artifact"]
                if Artifact:
                    continue

                # iEEG Processing
                dataArray_iEEG = block.groups['iEEG data'].data_arrays[nTrial]
                data_iEEG = dataArray_iEEG.data[:]
                assert int(
                    1 / dataArray_iEEG.dimensions[1].sampling_interval) == 2000, "iEEG Sampling interval must be 2000"
                # data_iEEG = data_iEEG[:, ::10]  # 降采样到 200Hz
                # data_iEEG = wavelet_denoise_multichannel(data_iEEG)
                data_iEEG = processor.filter_intracranial_signal(data_iEEG)[:, ::10]
                striEEGLabels = dataArray_iEEG.dimensions[0].labels

                iEEG_MNI_coords = np.array(block.groups['iEEG electrode information'].data_arrays['iEEG_Electrode_MNI_Coordinates'][:])

                # Scalp EEG Processing
                dataArray_ScalpEEG = block.groups['Scalp EEG data'].data_arrays[nTrial]
                data_ScalpEEG = dataArray_ScalpEEG.data[:]
                assert int(1 / dataArray_ScalpEEG.dimensions[
                    1].sampling_interval) == 200, "Scalp EEG Sampling interval must be 200"
                # data_ScalpEEG = wavelet_denoise_multichannel(data_ScalpEEG)
                data_ScalpEEG = processor.filter_extracranial_signal(data_ScalpEEG)
                strScalpEEGLabels = dataArray_ScalpEEG.dimensions[0].labels

                with open(f"info/S{target_subject_id}.txt", "w") as log:
                    log.write(f"sEEG channel labels: {', '.join(strScalpEEGLabels)}\n")
                    log.write(f"iEEG channel labels: {', '.join(striEEGLabels)}\n")
                    for index, label in enumerate(striEEGLabels):
                        log.write(f"{label} MNI coordinates: {iEEG_MNI_coords[index]}\n")

                # 滑动窗口切割与保存
                window_len = int(200 * 1)
                window_stride = int(200 * 0.1) if nTrial in train_idx else window_len  # 训练集使用10%重叠，验证集不重叠
                for i in range(0, data_ScalpEEG.shape[1] - window_len, window_stride):
                    iEEG_window = data_iEEG[:, i:i + window_len]
                    ScalpEEG_window = data_ScalpEEG[:, i:i + window_len]

                    iEEG_std = np.std(iEEG_window, axis=1, keepdims=True)
                    iEEG_mean = np.mean(iEEG_window, axis=1, keepdims=True)

                    ScalpEEG_std = np.std(ScalpEEG_window, axis=1, keepdims=True)
                    ScalpEEG_mean = np.mean(ScalpEEG_window, axis=1, keepdims=True)

                    if np.any(iEEG_std == 0) or np.any(ScalpEEG_std == 0):
                        continue

                    iEEG_window = (iEEG_window - iEEG_mean) / iEEG_std
                    ScalpEEG_window = (ScalpEEG_window - ScalpEEG_mean) / ScalpEEG_std

                    torch.save({
                        'iEEG': torch.tensor(iEEG_window).float(),
                        'iEEG_std': iEEG_std,
                        'iEEG_mean': iEEG_mean,
                        'ScalpEEG': torch.tensor(ScalpEEG_window).float(),
                        'ScalpEEG_std': ScalpEEG_std,
                        'ScalpEEG_mean': ScalpEEG_mean,
                        'striEEGLabels': striEEGLabels,
                        'strScalpEEGLabels': strScalpEEGLabels
                    },
                        f'data_preprocessed/S{target_subject_id}/{"train" if nTrial in train_idx else "val"}/trial_{section_id}_{nTrial}_window_{i}.pt')
