import cv2
import numpy as np
import os
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

def calculate_psnr(img1, img2):
    """计算峰值信噪比 (PSNR)"""
    if img1.dtype != img2.dtype:
        print("警告: 图像数据类型不一致")
    return psnr_metric(img1, img2, data_range=255)

def calculate_ssim(img1, img2):
    """计算结构相似性 (SSIM)"""
    try:
        return ssim_metric(img1, img2, data_range=255, channel_axis=2)
    except TypeError:
        return ssim_metric(img1, img2, data_range=255, multichannel=True)

def evaluate_images(generated_dir, gt_dir):
    """
    批量评估文件夹中的图片
    自动处理 'enhanced_' 前缀匹配
    """
    if not os.path.exists(generated_dir) or not os.path.exists(gt_dir):
        print(f"错误：路径不存在。\n生成目录: {generated_dir}\n原图目录: {gt_dir}")
        return

    gen_files = sorted(os.listdir(generated_dir))
    
    psnr_list = []
    ssim_list = []
    
    print(f"{'生成文件名':<25} | {'匹配原文件名':<15} | {'PSNR':<8} | {'SSIM':<8}")
    print("-" * 75)
    
    for filename in gen_files:
        # 1. 过滤非图片文件
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            continue
            
        # 2. 处理文件名匹配逻辑
        if filename.startswith("enhanced_"):
            gt_filename = filename.replace("enhanced_", "")
        else:
            gt_filename = filename 

        # 3. 构造路径
        gen_path = os.path.join(generated_dir, filename)
        gt_path = os.path.join(gt_dir, gt_filename)
        
        # 4. 检查原图是否存在
        if not os.path.exists(gt_path):
            found = False
            gt_name_no_ext = os.path.splitext(gt_filename)[0]
            for f in os.listdir(gt_dir):
                if f.startswith(gt_name_no_ext):
                    gt_path = os.path.join(gt_dir, f)
                    gt_filename = f
                    found = True
                    break
            if not found:
                print(f"{filename:<25} | {'未找到原图':<15} | N/A      | N/A")
                continue
            
        # 5. 读取图像
        img_gen = cv2.imread(gen_path)
        img_gt = cv2.imread(gt_path)
        
        if img_gen is None or img_gt is None:
            print(f"无法读取图片: {filename}")
            continue
            
        # 6. 强制尺寸一致 (如果尺寸不同，将生成的图resize成原图大小)
        if img_gen.shape != img_gt.shape:
            img_gen = cv2.resize(img_gen, (img_gt.shape[1], img_gt.shape[0]))
        
        # 7. 计算指标
        score_psnr = calculate_psnr(img_gt, img_gen)
        score_ssim = calculate_ssim(img_gt, img_gen)
        
        psnr_list.append(score_psnr)
        ssim_list.append(score_ssim)
        
        print(f"{filename:<25} | {gt_filename:<15} | {score_psnr:.2f}     | {score_ssim:.4f}")

    # 计算平均值
    if psnr_list:
        print("-" * 75)
        print(f"平均 PSNR: {np.mean(psnr_list):.4f}")
        print(f"平均 SSIM: {np.mean(ssim_list):.4f}")
        print("-" * 75)
    else:
        print("未成功计算任何图片，请检查文件名对应关系。")

if __name__ == "__main__":
    my_result_path = "./my_results"   
    dataset_high_path = "./my_photos" 
    evaluate_images(my_result_path, dataset_high_path)