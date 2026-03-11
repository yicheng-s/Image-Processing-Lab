def sliding_window(image, window_size, step_size):
    # window_size = (width, height)
    # image.shape = (height, width, channels)
    
    # 确保循环范围能覆盖图像，并且不做无用的越界切片
    for y in range(0, image.shape[0] - window_size[1] + 1, step_size[1]):
        for x in range(0, image.shape[1] - window_size[0] + 1, step_size[0]):
            # 提取窗口
            window = image[y: y + window_size[1], x: x + window_size[0]]
            
            # 双重保险：确保窗口尺寸完全符合要求
            if window.shape[0] != window_size[1] or window.shape[1] != window_size[0]:
                continue
                
            yield (x, y, window)