from ultralytics import YOLO
import cv2
import glob
import os
import time

# 配置 
TEST_IMAGE_PATH = 'my_test_images'
OUTPUT_PATH = 'output/yolo_results'
if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)

# 1. 加载预训练模型
# 第一次运行会自动下载 yolov8n.pt
print("[INFO] Loading YOLOv8 model...")
model = YOLO('yolov8n.pt') 
image_list = glob.glob(os.path.join(TEST_IMAGE_PATH, "*.*"))
print(f"[INFO] Starting detection on {len(image_list)} images...")

for img_path in image_list:
    filename = os.path.basename(img_path)
    img = cv2.imread(img_path)
    # 2. 推理与计时
    start_time = time.time()
    # classes=0 表示只检测人(person)
    results = model.predict(img, classes=[0], conf=0.5, verbose=False) 
    end_time = time.time()
    fps = 1 / (end_time - start_time)
    print(f"Image: {filename} | Time: {(end_time - start_time)*1000:.2f}ms")
    # 3. 绘制结果
    res_plotted = results[0].plot()
    # 保存
    cv2.imwrite(os.path.join(OUTPUT_PATH, f"yolo_{filename}"), res_plotted)

print(f"[INFO] Done. Results saved to {OUTPUT_PATH}")