

import torch
import numpy as np
import matplotlib.pyplot as plt
import rasterio
import warnings

# 忽略rasterio的警告
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

# 定义DCT和IDCT函数
def dct_2d(x):
    """
    2D DCT (Discrete Cosine Transform)
    """
    return torch.fft.rfft2(x)

def idct_2d(x):
    """
    2D IDCT (Inverse Discrete Cosine Transform)
    """
    return torch.fft.irfft2(x)

def visualize_dct(image, title):
    """
    可视化DCT结果
    """
    # 计算DCT
    dct_image = dct_2d(image)
    
    # 可视化原始图像和DCT结果
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # 原始图像
    if image.dim() == 2:
        axes[0].imshow(image.numpy(), cmap='gray')
    else:
        axes[0].imshow(image.numpy().transpose(1, 2, 0), cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # DCT结果
    if dct_image.dim() == 2:
        axes[1].imshow(np.log(np.abs(dct_image.numpy()) + 1), cmap='gray')
    else:
        axes[1].imshow(np.log(np.abs(dct_image.numpy().transpose(1, 2, 0)) + 1), cmap='gray')
    axes[1].set_title(f'{title} DCT')
    axes[1].axis('off')
    
    plt.show()

# 加载PAN和MS图像
pan_image_path = "/root/yaogan/WV2_data/train128/pan/1.tif"  # 替换为你的PAN图像路径
ms_image_path = "/root/yaogan/WV2_data/train128/ms/1.tif"    # 替换为你的MS图像路径

# 使用rasterio加载图像
with rasterio.open(pan_image_path) as pan_src:
    pan_image = pan_src.read(1)  # 读取单个波段

with rasterio.open(ms_image_path) as ms_src:
    ms_image = ms_src.read(1)  # 读取单个波段

# 将图像转换为Tensor
pan_tensor = torch.tensor(pan_image, dtype=torch.float32).unsqueeze(0)  # 添加批次维度
ms_tensor = torch.tensor(ms_image, dtype=torch.float32).unsqueeze(0)    # 添加批次维度

# 可视化PAN和MS图像的DCT结果
visualize_dct(pan_tensor, 'PAN')
visualize_dct(ms_tensor, 'MS')