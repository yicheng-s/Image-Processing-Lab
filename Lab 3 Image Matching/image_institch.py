import cv2
import numpy as np

def resize_image(img, max_width=800):
    """
    调整图片大小，防止分辨率过高导致内存不足或计算过慢。
    """
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img

def run_sift_workflow(img_left, img_right):
    print("\n=== 方法 1: SIFT 特征匹配与拼接 ===")
    
    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray_left, None)
    kp2, des2 = sift.detectAndCompute(gray_right, None)
    
    if des1 is None or des2 is None:
        print("错误：SIFT 未检测到特征点。")
        return

    index_params = dict(algorithm=1, trees=5) 
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)
    
    good = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good.append(m)

    print(f"SIFT 找到 {len(good)} 个优质匹配点。")
    
    vis_img = cv2.drawMatches(img_left, kp1, img_right, kp2, good, None, 
                              matchColor=(255, 255, 0),
                              singlePointColor=None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite("matches_sift.jpg", vis_img)
    print(">> 已生成连线图: matches_sift.jpg")

    if len(good) < 10:
        print("匹配点不足，无法拼接。")
        return

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    
    M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    
    if M is None:
        print("变换矩阵计算失败。")
        return

    h1, w1 = img_left.shape[:2]
    h2, w2 = img_right.shape[:2]
    pts_corners_right = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    pts_corners_right_transformed = cv2.perspectiveTransform(pts_corners_right, M)
    pts_corners_left = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    all_points = np.concatenate((pts_corners_left, pts_corners_right_transformed), axis=0)
    
    [x_min, y_min] = np.int32(all_points.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_points.max(axis=0).ravel() + 0.5)
    
    translation_dist = [-x_min, -y_min]
    H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]])
    
    result = cv2.warpPerspective(img_right, H_translation.dot(M), (x_max - x_min, y_max - y_min))
    result[translation_dist[1]:h1+translation_dist[1], translation_dist[0]:w1+translation_dist[0]] = img_left
    
    cv2.imwrite("result_sift.jpg", result)
    print(">> 已生成拼接图: result_sift.jpg")


def run_harris_workflow(img_left, img_right):
    print("\n=== 方法 2: Harris 角点检测与拼接 ===")
    
    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
    
    dst_left = cv2.cornerHarris(gray_left, 2, 3, 0.04)
    dst_right = cv2.cornerHarris(gray_right, 2, 3, 0.04)
    
    def get_harris_kps(dst, thresh_ratio=0.01):
        thresh = thresh_ratio * dst.max()
        ret, dst_thresh = cv2.threshold(dst, thresh, 255, 0)
        dst_thresh = np.uint8(dst_thresh)
        coords = np.argwhere(dst_thresh > 0)
        return [cv2.KeyPoint(float(c[1]), float(c[0]), 5) for c in coords]

    kp1 = get_harris_kps(dst_left, 0.02)
    kp2 = get_harris_kps(dst_right, 0.02)
    
    print(f"Harris 提取关键点 - 左: {len(kp1)}, 右: {len(kp2)}")
    
    if len(kp1) == 0 or len(kp2) == 0:
        print("错误：Harris 未检测到角点。")
        return

    sift = cv2.SIFT_create()
    kp1, des1 = sift.compute(gray_left, kp1)
    kp2, des2 = sift.compute(gray_right, kp2)
    
    if des1 is None or des2 is None: return

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    
    good = []
    for m, n in matches:
        if m.distance < 0.8 * n.distance:
            good.append(m)
            
    print(f"Harris 初步匹配数: {len(good)}")
    
    if len(good) < 4:
        print("警告：优质匹配不足，尝试强制使用 Top-Matches...")
        all_matches = [m for m, n in matches]
        all_matches = sorted(all_matches, key=lambda x: x.distance)
        good = all_matches[:30]

    if len(good) < 4:
        print("错误：无法找到足够的匹配点。")
        return

    vis_img = cv2.drawMatches(img_left, kp1, img_right, kp2, good, None, 
                              matchColor=(255, 255, 0), 
                              singlePointColor=None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite("matches_harris.jpg", vis_img)
    print(">> 已生成连线图: matches_harris.jpg")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    
    M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 10.0)
    
    if M is None:
        print("Harris 变换矩阵计算失败。")
        return
        
    h1, w1 = img_left.shape[:2]
    h2, w2 = img_right.shape[:2]
    pts_corners_right = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    pts_corners_right_transformed = cv2.perspectiveTransform(pts_corners_right, M)
    pts_corners_left = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    all_points = np.concatenate((pts_corners_left, pts_corners_right_transformed), axis=0)
    
    [x_min, y_min] = np.int32(all_points.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_points.max(axis=0).ravel() + 0.5)
    
    translation_dist = [-x_min, -y_min]
    H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]])
    
    result = cv2.warpPerspective(img_right, H_translation.dot(M), (x_max - x_min, y_max - y_min))
    result[translation_dist[1]:h1+translation_dist[1], translation_dist[0]:w1+translation_dist[0]] = img_left
    
    cv2.imwrite("result_harris.jpg", result)
    print(">> 已生成拼接图: result_harris.jpg")

if __name__ == "__main__":
    print("正在读取 left.jpg 和 right.jpg ...")
    img1 = cv2.imread('left.jpg')
    img2 = cv2.imread('right.jpg')
    
    if img1 is None or img2 is None:
        print("错误：找不到图片，请确保当前文件夹下有 left.jpg 和 right.jpg")
    else:

        img1 = resize_image(img1, 800)
        img2 = resize_image(img2, 800)

        run_sift_workflow(img1, img2)
        run_harris_workflow(img1, img2)
        
    print("\n任务完成。")
