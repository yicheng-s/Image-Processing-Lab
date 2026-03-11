import cv2
import numpy as np

def high_quality_sketch(image_path, sigma_s=60, sigma_r=0.45, ksize=25, sigma1=1, sigma2=2.2, threshold=8):
    """
    生成高质量、线条流畅的素描风格图像。
    此方法结合了边缘保护滤波和差分高斯，以在保证速度的同时提高线条质量。

    参数:
    - image_path: 输入图像的路径。
    - sigma_s: 边缘保护滤波器的平滑力度 (0-200)。值越大，平滑区域越广，会抹去一些小细节。
    - sigma_r: 边缘保护滤波器的边缘敏感度 (0-1)。值越小，对边缘越敏感，保留的细节越多。
    - ksize: DoG中高斯模糊核的大小，必须为奇数。
    - sigma1: DoG中第一个（较小）高斯模糊的标准差。
    - sigma2: DoG中第二个（较大）高斯模糊的标准差。
    - threshold: 最终的二值化阈值 (0-255)，决定线条的多少。

    返回:
    - 最终的黑白素描图像，或在出错时返回 None。
    """
    try:
        # 1. 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}。请确保文件存在于脚本相同目录下。")
        print(f"成功读取图片: {image_path}")

        # 2. 关键步骤：应用边缘保护滤波
        # 这一步在平滑图像的同时保留了边缘，是高质量线条的基础。
        print("步骤 1: 应用边缘保护滤波以强化轮廓...")
        # 注意：这里我们直接对彩色图像进行滤波，效果通常更好
        filtered_img = cv2.edgePreservingFilter(img, flags=cv2.RECURS_FILTER, sigma_s=sigma_s, sigma_r=sigma_r)
        
        # 将滤波后的结果转为灰度图
        gray_filtered = cv2.cvtColor(filtered_img, cv2.COLOR_BGR2GRAY)
        
        # 3. 在滤波后的图像上应用差分高斯 (DoG) 以提取线条
        print("步骤 2: 应用差分高斯提取线条...")
        # 较窄的高斯模糊
        blur1 = cv2.GaussianBlur(gray_filtered, (ksize, ksize), sigma1)
        # 较宽的高斯模糊
        blur2 = cv2.GaussianBlur(gray_filtered, (ksize, ksize), sigma2)
        # 计算差分
        diff = cv2.subtract(blur1, blur2)
        
        # 4. 阈值化和反色，得到最终的白底黑线图
        print("步骤 3: 进行阈值化处理...")
        _, result = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        # 反色得到白底黑线
        final_sketch = cv2.bitwise_not(result)
        
        print("处理完成！")
        return final_sketch

    except (FileNotFoundError, Exception) as e:
        print(f"发生错误: {e}")
        return None

# --- 主程序 ---
if __name__ == '__main__':
    # 假设 '1.jpg' 和这个python脚本在同一个文件夹下
    input_file = 'syc_flow_0.jpg'
    output_file = 'High_Quality_Sketch.jpg'
    
    # --- 您可以在这里重点调试这两个参数 ---
    # 边缘保护滤波器参数
    # sigma_s: 控制平滑区域的大小。推荐范围 50-100。
    # sigma_r: 控制对边缘的敏感度。推荐范围 0.3-0.6。值越小，边缘保留越好。
    param_sigma_s = 70
    param_sigma_r = 0.5
    
    # 差分高斯参数 (通常不需要大改)
    param_threshold = 6  # 阈值，值越小，线条越多越细；值越大，线条越少越干净。
    # ------------------------------------
    
    sketch_image = high_quality_sketch(input_file, 
                                       sigma_s=param_sigma_s, 
                                       sigma_r=param_sigma_r,
                                       threshold=param_threshold)
    
    # 保存结果
    if sketch_image is not None:
        cv2.imwrite(output_file, sketch_image)
        print(f"\n高质量素描图已成功保存为 '{output_file}'")
        
        # 如果您想在运行时直接看到图片，可以取消下面代码的注释
        # cv2.imshow('Original Image', cv2.imread(input_file))
        # cv2.imshow('High Quality Sketch', sketch_image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
