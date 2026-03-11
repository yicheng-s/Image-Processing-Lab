# 数字图像处理经典实验集合
本项目包含**数字图像处理**课程五大核心实验，基于Python+OpenCV/Numpy实现，覆盖从基础图像处理到高级视觉任务的完整流程，代码简洁易懂，配套实验报告与可视化结果。

## 项目结构

Image-Processing-Lab/

├── lab1-edge-detection/          # 实验 1：边缘检测

├── lab2-image-interpolation/     # 实验 2：图像插值

├── lab3-image-matching/          # 实验 3：图像匹配

├── lab4-restoration-enhancement/ # 实验 4：图像复原与增强

├── lab5-object-detection/        # 实验 5：目标检测

└── README.md                     # 项目总文档

## 实验内容概览

| 实验序号 | 中文名称       | 英文名称                        | 核心实现                                                     |
| -------- | -------------- | ------------------------------- | ------------------------------------------------------------ |
| 实验1    | 边缘检测       | Edge Detection                  | 实现Sobel、Laplacian、Canny等经典边缘检测算子，对比不同算子的检测效果 |
| 实验2    | 图像插值       | Image Interpolation             | 实现最近邻插值、双线性插值、双三次插值，完成图像缩放与分辨率重建 |
| 实验3    | 图像匹配       | Image Matching                  | 实现模板匹配与SIFT/SURF特征点匹配，完成目标定位与相似图像检索 |
| 实验4    | 图像复原与增强 | Image Restoration & Enhancement | 实现高斯滤波/中值滤波去噪、直方图均衡化增强对比度、逆滤波复原模糊图像 |
| 实验5    | 目标检测       | Object Detection                | 基于HOG特征+SVM分类器或轮廓检测算法，实现简单场景下的目标识别与定位 |

## 环境依赖
- Python 3.8+
- OpenCV-Python
- NumPy
- Matplotlib（可视化）
- scikit-image（可选，部分高级算法）

安装依赖：
```bash
pip install opencv-python numpy matplotlib scikit-image
```

## 快速开始

进入对应实验目录，直接运行核心代码即可：

```
# 运行实验1：边缘检测
cd lab1-edge-detection
python edge_detection.py

# 运行实验2：图像插值
cd lab2-image-interpolation
python interpolation.py

# 其他实验同理
```

## 实验结果与可视化

每个实验均包含**输入图像→处理后图像**的对比可视化，例如：

- 边缘检测：对比不同算子的边缘提取效果
- 图像插值：对比不同插值方法的缩放后图像清晰度
- 图像匹配：可视化匹配到的目标区域与特征点
- 图像复原：对比去噪 / 增强前后的图像质量
- 目标检测：框选出检测到的目标并标注类别

## 核心技术点

- **基础图像处理**：灰度转换、滤波、直方图操作、形态学运算
- **边缘与特征**：梯度算子、边缘检测、特征点提取与匹配
- **图像重建**：插值算法、图像去噪与复原
- **视觉任务**：模板匹配、轮廓检测、HOG 特征与目标检测

## 参考资料

1. 冈萨雷斯《数字图像处理（第四版）》
2. OpenCV 官方文档：https://docs.opencv.org/
3. scikit-image 官方文档：https://scikit-image.org/
4. 《Computer Vision: Algorithms and Applications》