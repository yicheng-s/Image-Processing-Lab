import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import time

try:
    from retinex_net import SimpleRetinexNet
except ImportError:
    print("错误：找不到 retinex_net.py，请确保该文件在当前目录下。")
    exit()

def predict_custom_photos():
    # 1. 配置路径
    input_folder = './my_photos'     
    output_folder = './my_results'     
    model_path = 'retinex_model.pth'  
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"错误：找不到模型文件 {model_path}。请先运行 retinex_net.py 进行训练！")
        return

    os.makedirs(output_folder, exist_ok=True)
    
    # 2. 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"正在使用设备: {device} 进行推理...")

    # 3. 加载模型
    model = SimpleRetinexNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval() 

    # 4. 定义预处理
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    # 5. 开始处理
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(supported_formats)]

    if len(image_files) == 0:
        print(f"在 {input_folder} 中没有找到图片。")
        return

    print(f"找到 {len(image_files)} 张图片，开始增强...")

    with torch.no_grad(): # 不计算梯度，节省内存
        for img_name in image_files:
            img_path = os.path.join(input_folder, img_name)
            
            try:
                # 打开图片
                original_img = Image.open(img_path).convert('RGB')

                # 预处理
                img_tensor = transform(original_img).unsqueeze(0).to(device) # 增加 batch 维度 [1, 3, H, W]

                # 推理
                start_time = time.time()
                _, _, enhanced_tensor = model(img_tensor)
                
                # 后处理
                enhanced_tensor = enhanced_tensor.squeeze(0).cpu() # 去掉 batch 维度
                enhanced_img_np = enhanced_tensor.permute(1, 2, 0).numpy() * 255.0
                enhanced_img_np = np.clip(enhanced_img_np, 0, 255).astype(np.uint8)
                
                # 保存
                save_name = f"enhanced_{img_name}"
                save_path = os.path.join(output_folder, save_name)
                Image.fromarray(enhanced_img_np).save(save_path)
                
                print(f"[成功] {img_name} -> {save_name} (耗时: {time.time()-start_time:.3f}s)")
                
            except Exception as e:
                print(f"[失败] 处理 {img_name} 时出错: {e}")

    print(f"\n全部完成！结果已保存在 {output_folder} 文件夹中。")

if __name__ == "__main__":
    predict_custom_photos()