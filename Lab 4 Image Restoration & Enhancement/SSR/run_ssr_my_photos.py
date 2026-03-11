import cv2
import numpy as np
import os
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

# 1. SSR 核心算法实现
def robust_normalize(img_data):
    """
    稳健归一化：防止画面泛白
    使用均值和标准差动态确定截断范围
    """
    mean = np.mean(img_data)
    std = np.std(img_data)
    min_val = mean - 2.0 * std
    max_val = mean + 2.0 * std
    img_data = (img_data - min_val) / (max_val - min_val) * 255.0
    return np.clip(img_data, 0, 255).astype(np.uint8)

def single_scale_retinex(img, sigma):
    """单尺度 Retinex 计算公式"""
    double_img = img.astype(np.float64) + 1.0
    gaussian = cv2.GaussianBlur(double_img, (0, 0), sigma)
    log_img = np.log(double_img)
    log_gaussian = np.log(gaussian)
    retinex = log_img - log_gaussian
    return robust_normalize(retinex)

def process_image_hsv(img, sigma):
    """
    在 HSV 空间处理 V 通道 (亮度)，保持颜色自然
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_ssr = single_scale_retinex(v, sigma)
    merged_hsv = cv2.merge([h, s, v_ssr])
    return cv2.cvtColor(merged_hsv, cv2.COLOR_HSV2BGR)

# 2. 评价指标计算
def calculate_metrics(img1, img2):
    """计算 PSNR 和 SSIM"""
    # 统一尺寸 (防止因为微小差异报错)
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    psnr = psnr_metric(img1, img2, data_range=255)
    try:
        ssim = ssim_metric(img1, img2, data_range=255, channel_axis=2)
    except TypeError:
        ssim = ssim_metric(img1, img2, data_range=255, multichannel=True)
    return psnr, ssim

# 3. 主程序：处理文件夹
def main():
    # 配置路径
    input_dir = './my_photos'       # 你的输入文件夹
    output_dir = './my_results_ssr' # 结果保存位置
    sigma = 300                     # SSR 尺度因子 (300效果较自然)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"正在读取 {input_dir} 中的照片...")
    print("-" * 60)
    print(f"{'文件名':<15} | {'状态':<10} | {'PSNR (vs 原图)':<15} | {'SSIM (vs 原图)':<15}")
    print("-" * 60)

    # 支持的文件格式
    valid_exts = ('.jpg', '.png', '.jpeg', '.bmp')
    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_exts)])

    if not files:
        print("错误：在 my_photos 文件夹里没找到图片！")
        return

    metrics_psnr = []
    metrics_ssim = []

    for f in files:
        img_path = os.path.join(input_dir, f)
        original_img = cv2.imread(img_path)
        
        if original_img is None:
            print(f"{f:<15} | 读取失败")
            continue
            
        # --- 核心步骤：调用 SSR 算法 ---
        enhanced_img = process_image_hsv(original_img, sigma)
        
        save_name = f"ssr_{f}"
        save_path = os.path.join(output_dir, save_name)
        cv2.imwrite(save_path, enhanced_img)
        
        # --- 计算指标 (分析变化程度) ---
        p, s = calculate_metrics(original_img, enhanced_img)
        metrics_psnr.append(p)
        metrics_ssim.append(s)
        
        print(f"{f:<15} | 完成       | {p:.4f}          | {s:.4f}")

    print("-" * 60)
    print(f"处理完成！增强后的图片已保存在: {output_dir}")
    if metrics_psnr:
        print(f"平均 PSNR: {np.mean(metrics_psnr):.4f} (数值越低说明亮度提升越明显)")
        print(f"平均 SSIM: {np.mean(metrics_ssim):.4f} (数值越低说明结构显现越明显)")

if __name__ == '__main__':
    main()