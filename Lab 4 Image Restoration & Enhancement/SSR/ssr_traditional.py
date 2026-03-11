import cv2
import numpy as np
import os

def robust_normalize(img_data):
    """
    更稳健的归一化方法：
    使用均值和标准差来确定动态范围，避免极亮/极暗噪点导致整体画面泛白。
    """
    mean = np.mean(img_data)
    std = np.std(img_data)
    
    min_val = mean - 2.0 * std
    max_val = mean + 2.0 * std
    
    img_data = (img_data - min_val) / (max_val - min_val) * 255.0
    img_data = np.clip(img_data, 0, 255).astype(np.uint8)
    return img_data

def single_scale_retinex(img, sigma):
    """
    单尺度 Retinex 核心算法
    """
    # 1. 转换为浮点型并+1防止log(0)
    double_img = img.astype(np.float64) + 1.0
    
    # 2. 高斯模糊 (模拟光照分量 L)
    gaussian = cv2.GaussianBlur(double_img, (0, 0), sigma)
    
    # 3. 对数域相减 (log R = log S - log L)
    log_img = np.log(double_img)
    log_gaussian = np.log(gaussian)
    retinex = log_img - log_gaussian
    
    # 4. 使用稳健的归一化
    retinex = robust_normalize(retinex)
    
    return retinex

def process_image_hsv(img, sigma):
    """
    【改进点】：在 HSV 空间只处理 V (亮度) 通道
    优点：防止 RGB 独立处理导致的颜色失真
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    v_ssr = single_scale_retinex(v, sigma)
    
    merged_hsv = cv2.merge([h, s, v_ssr])
    result = cv2.cvtColor(merged_hsv, cv2.COLOR_HSV2BGR)
    return result

def process_image_rgb(img, sigma):
    """
    传统的 RGB 三通道独立处理
    """
    b, g, r = cv2.split(img)
    r_ssr = single_scale_retinex(r, sigma)
    g_ssr = single_scale_retinex(g, sigma)
    b_ssr = single_scale_retinex(b, sigma)
    result = cv2.merge([b_ssr, g_ssr, r_ssr])
    return result

def process_folder(input_folder, output_folder, sigma=80, use_hsv=True):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    if len(files) == 0:
        print(f"在 {input_folder} 没有找到图片！")
        return

    print(f"开始处理，模式: {'HSV (颜色保持)' if use_hsv else 'RGB (传统)'}，Sigma: {sigma}")

    for f in files:
        path = os.path.join(input_folder, f)
        img = cv2.imread(path)
        
        if img is None:
            continue

        if use_hsv:
            result = process_image_hsv(img, sigma)
        else:
            result = process_image_rgb(img, sigma)
        
        save_name = f"ssr_{f}"
        cv2.imwrite(os.path.join(output_folder, save_name), result)
        print(f"Processed {f} -> {save_name}")

if __name__ == '__main__':
    INPUT_DIR = './dataset/train/low'   
    OUTPUT_DIR = './results_ssr'
    SIGMA = 300 
    USE_HSV = True 
    process_folder(INPUT_DIR, OUTPUT_DIR, sigma=SIGMA, use_hsv=USE_HSV)