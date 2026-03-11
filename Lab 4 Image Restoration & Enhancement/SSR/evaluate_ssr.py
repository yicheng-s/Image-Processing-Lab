import cv2
import numpy as np
import os
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

def calculate_psnr(img1, img2):
    """计算峰值信噪比 (PSNR)"""
    return psnr_metric(img1, img2, data_range=255)

def calculate_ssim(img1, img2):
    """计算结构相似性 (SSIM)"""
    try:
        return ssim_metric(img1, img2, data_range=255, channel_axis=2)
    except TypeError:
        return ssim_metric(img1, img2, data_range=255, multichannel=True)

def evaluate_ssr_results(ssr_dir, gt_dir):
    """
    评估 SSR 结果
    自动去除 'ssr_' 前缀进行文件名匹配
    """
    if not os.path.exists(ssr_dir) or not os.path.exists(gt_dir):
        print("错误：文件夹路径不存在，请检查配置。")
        return

    # 获取SSR生成的所有文件
    files = sorted([f for f in os.listdir(ssr_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    psnr_list = []
    ssim_list = []
    
    print(f"{'SSR增强图':<25} | {'参考原图(GT)':<20} | {'PSNR':<8} | {'SSIM':<8}")
    print("-" * 80)
    
    for filename in files:
        # 1. 匹配逻辑：去除 'ssr_' 前缀
        if filename.startswith("ssr_"):
            gt_filename = filename.replace("ssr_", "")
        else:
            gt_filename = filename # 防止没有前缀的情况
            
        # 2. 构造路径
        ssr_path = os.path.join(ssr_dir, filename)
        gt_path = os.path.join(gt_dir, gt_filename)
        
        # 3. 检查GT是否存在
        if not os.path.exists(gt_path):
            # 尝试忽略后缀名匹配 (例如 ssr_1.jpg 匹配 1.png)
            gt_name_no_ext = os.path.splitext(gt_filename)[0]
            found = False
            for f in os.listdir(gt_dir):
                if f.startswith(gt_name_no_ext) and os.path.splitext(f)[0] == gt_name_no_ext:
                    gt_path = os.path.join(gt_dir, f)
                    gt_filename = f
                    found = True
                    break
            if not found:
                # print(f"跳过: 未找到 {gt_filename} 对应的参考图")
                continue
        
        # 4. 读取图片
        img_ssr = cv2.imread(ssr_path)
        img_gt = cv2.imread(gt_path)
        
        if img_ssr is None or img_gt is None:
            continue
            
        # 5. 统一尺寸 (SSR处理可能不会改变尺寸，但为了保险)
        if img_ssr.shape != img_gt.shape:
            img_ssr = cv2.resize(img_ssr, (img_gt.shape[1], img_gt.shape[0]))
            
        # 6. 计算指标
        score_psnr = calculate_psnr(img_gt, img_ssr)
        score_ssim = calculate_ssim(img_gt, img_ssr)
        
        psnr_list.append(score_psnr)
        ssim_list.append(score_ssim)
        
        print(f"{filename:<25} | {gt_filename:<20} | {score_psnr:.2f}     | {score_ssim:.4f}")

    # 打印平均值
    if psnr_list:
        print("-" * 80)
        print(f"平均 PSNR: {np.mean(psnr_list):.4f}")
        print(f"平均 SSIM: {np.mean(ssim_list):.4f}")
        print("-" * 80)
    else:
        print("未成功计算任何图片，请检查路径和文件名是否对应。")

if __name__ == "__main__":
    ssr_output_path = './results_ssr'
    gt_path = './dataset/train/high'
    evaluate_ssr_results(ssr_output_path, gt_path)