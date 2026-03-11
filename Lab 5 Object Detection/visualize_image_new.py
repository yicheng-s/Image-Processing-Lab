import numpy as np 
import cv2, joblib, os
import Sliding as sd
# 注意：这里改用我们自己优化的 nms 模块，或者你可以继续用 imutils
# from imutils.object_detection import non_max_suppression 
from nms import non_max_suppression_fast 
from skimage.feature import hog
from skimage import color
from skimage.transform import pyramid_gaussian

# 路径检查
model_path = 'models/models.dat'
if not os.path.exists(model_path):
    print("Error: 模型文件不存在，请先运行 training_SVM.py")
    exit()

# 读取图片
image_path = 'test/test.jpg' # 建议改为你的图片路径
if not os.path.exists(image_path):
    print(f"Error: 图片 {image_path} 不存在")
    exit()

image = cv2.imread(image_path)

# --- 优化1: 等比例缩放，而不是强制拉伸 ---
target_width = 400
h, w = image.shape[:2]
ratio = target_width / float(w)
dim = (target_width, int(h * ratio))
image = cv2.resize(image, dim)
# --------------------------------------

size = (64, 128)
step_size = (10, 10) # 步长稍微加大一点可以提高速度
downscale = 1.25
detections = []
scale = 0

print("Loading model...")
model = joblib.load(model_path)
print("Starting detection...")

# 遍历金字塔
for im_scaled in pyramid_gaussian(image, downscale=downscale):
    # 检查缩放后的图像是否已经小于检测窗口
    if im_scaled.shape[0] < size[1] or im_scaled.shape[1] < size[0]:
        break
        
    # 滑动窗口
    for (x, y, window) in sd.sliding_window(im_scaled, size, step_size):
        # 转换为灰度图 (skimage读取的pyramid是float64且是RGB/Gray，需要注意)
        # pyramid_gaussian 返回的是 0-1 的 float，需要转回 0-255 的 uint8 给 cv2 处理习惯吗？
        # 其实 skimage.hog 可以处理 float。这里保持统一转灰度。
        if window.ndim == 3:
            window = color.rgb2gray(window)
            
        # 提取特征
        fd = hog(window, orientations=9, pixels_per_cell=(8,8), 
                 visualize=False, cells_per_block=(3,3))
        fd = fd.reshape(1, -1)
        
        # 预测
        pred = model.predict(fd)
        
        if pred == 1:
            # 获取置信度
            score = model.decision_function(fd)[0]
            
            # --- 优化2: 提高一点阈值减少误检 ---
            if score > 0.6: 
                # 恢复坐标到原图尺寸
                # 注意：raw_x = x * (downscale^scale)
                final_x = int(x * (downscale**scale))
                final_y = int(y * (downscale**scale))
                final_w = int(size[0] * (downscale**scale))
                final_h = int(size[1] * (downscale**scale))
                
                detections.append((final_x, final_y, score, final_w, final_h))
                
    scale += 1

clone = image.copy()
# 格式化数据以适配 NMS
rects = np.array([[x, y, x + w, y + h] for (x, y, _, w, h) in detections])
scores = np.array([score for (x, y, score, w, h) in detections])

print(f"Detected {len(detections)} boxes before NMS")

# 使用优化后的 NMS
pick = non_max_suppression_fast(rects, probs=scores, overlapThresh=0.3)

print(f"Detected {len(pick)} boxes after NMS")

for (startX, startY, endX, endY) in pick:
    cv2.rectangle(clone, (startX, startY), (endX, endY), (0, 255, 0), 2)
    # 稍微美化一下文字
    cv2.putText(clone, 'Person', (startX, startY - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

output_dir = 'output'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

cv2.imwrite(f'{output_dir}/optimized_result.jpg', clone)
print("Done.")