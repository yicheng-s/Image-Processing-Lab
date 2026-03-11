import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from skimage.metrics import structural_similarity as ssim
import os

def calculate_metrics(original, recovered):
    l2_loss = np.mean((original.astype(float) - recovered.astype(float)) ** 2)
    ssim_val = ssim(original, recovered, channel_axis=2, data_range=255)
    return l2_loss, ssim_val

def nearest_neighbor_inpaint(img, mask):
    """最近邻插值修复"""
    result = img.copy()
    h, w = mask.shape[:2]
    known_points = np.where(mask == 255)
    known_values = img[known_points[0], known_points[1]]
    
    unknown_points = np.where(mask == 0)
    for y, x in zip(unknown_points[0], unknown_points[1]):
  
        dist = (known_points[0] - y)**2 + (known_points[1] - x)**2
        nearest_idx = np.argmin(dist)
        result[y, x] = known_values[nearest_idx]
    return result

def bilinear_inpaint(img, mask):
    """双线性插值修复"""
    mask_uint8 = mask.astype(np.uint8)
    return cv2.inpaint(img, cv2.bitwise_not(mask_uint8), 3, cv2.INPAINT_TELEA)

def rbf_inpaint(img, mask):
    """RBF插值修复 (计算量大，建议下采样处理)"""
    h, w, c = img.shape
    result = img.copy()
    
    coords_known = np.column_stack(np.where(mask == 255))
    coords_unknown = np.column_stack(np.where(mask == 0))
    
    sample_idx = np.random.choice(len(coords_known), min(1000, len(coords_known)), replace=False)
    train_coords = coords_known[sample_idx]
    
    for i in range(3): 
        train_values = img[train_coords[:, 0], train_coords[:, 1], i]
        interp = RBFInterpolator(train_coords, train_values, kernel='thin_plate_spline')
        result[coords_unknown[:, 0], coords_unknown[:, 1], i] = interp(coords_unknown)
    
    return np.clip(result, 0, 255).astype(np.uint8)

def run_experiment(image_path, mask_path, output_dir):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    
    original = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    corrupted = original.copy()
    corrupted[mask == 0] = 0
    cv2.imwrite(os.path.join(output_dir, 'input.jpg'), corrupted)
    cv2.imwrite(os.path.join(output_dir, 'mask.jpg'), mask)

    print(f"Processing {image_path}...")
    res_nn = nearest_neighbor_inpaint(original, mask)
    cv2.imwrite(os.path.join(output_dir, 'nearest_inpainted.jpg'), res_nn)
    
    res_bl = bilinear_inpaint(original, mask)
    cv2.imwrite(os.path.join(output_dir, 'bilinear_inpainted.jpg'), res_bl)
    
    res_rbf = rbf_inpaint(original, mask)
    cv2.imwrite(os.path.join(output_dir, 'rbf_inpainted.jpg'), res_rbf)

    methods = ['Nearest', 'Bilinear', 'RBF']
    results = [res_nn, res_bl, res_rbf]
    l2_losses = []
    ssim_scores = []

    for res in results:
        l2, s = calculate_metrics(original, res)
        l2_losses.append(l2)
        ssim_scores.append(s)

    plt.figure()
    plt.bar(methods, l2_losses, color=['blue', 'green', 'red'])
    plt.title('L2 Loss Comparison')
    plt.savefig(os.path.join(output_dir, 'l2_loss_comparison.png'))
    plt.close()

    plt.figure()
    plt.bar(methods, ssim_scores, color=['blue', 'green', 'red'])
    plt.title('SSIM Comparison')
    plt.savefig(os.path.join(output_dir, 'ssim_comparison.png'))
    plt.close()

images = ['ancient.jpg', 'duck.jpg', 'people.jpg', 'syc.jpg', 'lena.jpg']
for img_name in images:
    if os.path.exists(img_name):
        run_experiment(img_name, 'mask.jpg', f'output_{img_name.split(".")[0]}')