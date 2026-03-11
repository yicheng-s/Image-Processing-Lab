import cv2
import joblib
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import color, exposure  
from skimage.transform import pyramid_gaussian
from imutils.object_detection import non_max_suppression
import imutils
import Sliding as sd 

# 参数配置 
MODEL_PATH = 'models/models.dat'
TEST_DIR = 'my_test_images/'
OUTPUT_DIR = 'output/'
SIZE = (64, 128)     
STEP_SIZE = (10, 10)  
DOWNSCALE = 1.2      
MIN_CONFIDENCE = 0.6 

# 生成 HOG 特征可视化图 
def generate_hog_visualization(image_path, save_path):
    """
    生成并保存 HOG 特征的可视化对比图
    这对实验报告非常重要，用于展示算法提取了什么特征
    """
    img = cv2.imread(image_path)
    if img is None: return

    # 调整大小，方便展示
    img_resized = imutils.resize(img, width=400)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # 计算 HOG 特征和可视化图像
    # visualize=True 会返回特征向量(fd)和可视化图像(hog_image)
    fd, hog_image = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                        cells_per_block=(3, 3), visualize=True)

    # 增强 HOG 图像的对比度
    # 这一步对于报告展示至关重要
    hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))

    # 使用 Matplotlib 绘制对比图
    plt.figure(figsize=(10, 5))

    # 原图
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')
    # HOG特征
    plt.subplot(1, 2, 2)
    plt.imshow(hog_image_rescaled, cmap='gray')
    plt.title('HOG Feature Visualization')
    plt.axis('off')

    # 保存图片
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close() # 关闭画布，释放内存
    print(f"HOG visualization saved: {save_path}")

def apply_clahe(image):
    """CLAHE 光照自适应均衡化"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(gray)

def detect_person_improved(image_path, model):
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"Error: Can't open {image_path}")
        return
    # 1. 调整图片大小
    h, w = original_img.shape[:2]
    if w > 800:
        img = imutils.resize(original_img, width=800)
    elif w < 100:
        img = imutils.resize(original_img, width=400)
    else:
        img = original_img.copy()
    # 2. 应用 CLAHE
    gray_img = apply_clahe(img)
    detections = []
    scale = 0
    print(f"Detecting: {os.path.basename(image_path)} (Size: {img.shape[:2]})")
    # 3. 滑动窗口
    for im_scaled in pyramid_gaussian(gray_img, downscale=DOWNSCALE):
        if im_scaled.shape[0] < SIZE[1] or im_scaled.shape[1] < SIZE[0]:
            break
        for (x, y, window) in sd.sliding_window(im_scaled, SIZE, STEP_SIZE):
            if window.shape[0] != SIZE[1] or window.shape[1] != SIZE[0]:
                continue
            # HOG 特征提取
            fd = hog(window, orientations=9, pixels_per_cell=(8, 8),
                     visualize=False, cells_per_block=(3, 3))
            fd = fd.reshape(1, -1)
            # 预测
            score = model.decision_function(fd)[0]
            if score > MIN_CONFIDENCE:
                actual_x = int(x * (DOWNSCALE ** scale))
                actual_y = int(y * (DOWNSCALE ** scale))
                w_box = int(SIZE[0] * (DOWNSCALE ** scale))
                h_box = int(SIZE[1] * (DOWNSCALE ** scale))
                detections.append((actual_x, actual_y, score, w_box, h_box))  
        scale += 1
    # 4. NMS
    clone = img.copy()
    if len(detections) > 0:
        rects = np.array([[x, y, x + w, y + h] for (x, y, score, w, h) in detections])
        scores = np.array([score for (x, y, score, w, h) in detections])
        pick = non_max_suppression(rects, probs=scores, overlapThresh=0.3)
        print(f"Found {len(pick)} final boxes.")
        for (x1, y1, x2, y2) in pick:
            cv2.rectangle(clone, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(clone, 'Person', (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        print("No person detected.")

    save_path = os.path.join(OUTPUT_DIR, f"result_{os.path.basename(image_path)}")
    cv2.imwrite(save_path, clone)

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    # 加载模型
    print("Loading SVM model...")
    model = joblib.load(MODEL_PATH)
    # 获取图片列表
    test_images = glob.glob(os.path.join(TEST_DIR, "*.*"))
    test_images = [f for f in test_images if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not test_images:
        print(f"No images found in {TEST_DIR}")
    
    for img_path in test_images:
        # 生成 HOG 特征图 
        vis_save_path = os.path.join(OUTPUT_DIR, f"hog_vis_{os.path.basename(img_path)}")
        generate_hog_visualization(img_path, vis_save_path)
        
        # 执行目标检测
        detect_person_improved(img_path, model)
        print("-" * 30)