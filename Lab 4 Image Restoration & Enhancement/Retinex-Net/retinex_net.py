import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss

# 1. 模型定义 (DecomNet + EnhanceNet)
class SimpleRetinexNet(nn.Module):
    def __init__(self):
        super(SimpleRetinexNet, self).__init__()
        self.decom_conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 4, 3, 1, 1), nn.Sigmoid()
        )
        self.enhance_conv = nn.Sequential(
            nn.Conv2d(4, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 1, 1, 1, 0) 
        )

    def forward(self, x):
        out_decom = self.decom_conv(x)
        R = out_decom[:, 0:3, :, :]
        L = out_decom[:, 3:4, :, :]
        
        # 增强光照 (把R和L拼起来送入增强网络)
        input_enhance = torch.cat((R, L), dim=1)
        L_delta = self.enhance_conv(input_enhance)
        L_enhanced = torch.sigmoid(L + L_delta) 
        
        # 重建图像 = R * L_enhanced
        I_enhanced = R * L_enhanced
        return R, L, I_enhanced

# 2. 数据集加载 (已修复 .DS_Store 报错问题)
class LOLDataset(Dataset):
    def __init__(self, root_dir, mode='train'):
        self.low_path = os.path.join(root_dir, mode, 'low')
        self.high_path = os.path.join(root_dir, mode, 'high')
        
        self.files = sorted([
            f for f in os.listdir(self.low_path) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
        ])
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)), # 训练时统一大小
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        
        low_img_path = os.path.join(self.low_path, file_name)
        high_img_path = os.path.join(self.high_path, file_name)
        
        low_img = Image.open(low_img_path).convert('RGB')
        high_img = Image.open(high_img_path).convert('RGB')
        
        return self.transform(low_img), self.transform(high_img), file_name

# 3. 损失函数
class RetinexLoss(nn.Module):
    def __init__(self):
        super(RetinexLoss, self).__init__()
    
    def forward(self, R_low, L_low, I_enhanced, high_img):
        # 重建损失
        recon_loss = F.l1_loss(I_enhanced, high_img)
        # 光照平滑损失
        tv_loss = torch.mean(torch.abs(L_low[:, :, :-1, :] - L_low[:, :, 1:, :])) + \
                  torch.mean(torch.abs(L_low[:, :, :, :-1] - L_low[:, :, :, 1:]))
        return recon_loss + 0.01 * tv_loss

# 4. 主程序
def calculate_metrics(img1, img2):
    p = psnr_loss(img1, img2, data_range=255)
    s = ssim_loss(img1, img2, data_range=255, channel_axis=2)
    return p, s

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    DATASET_DIR = './dataset' 
    os.makedirs('./results', exist_ok=True)
    
    # 加载数据
    try:
        train_dataset = LOLDataset(DATASET_DIR, mode='train')
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        # 简单起见，测试也用训练集的前几张
        test_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    except Exception as e:
        print(f"数据加载出错: {e}")
        return

    model = SimpleRetinexNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = RetinexLoss()

    # --- 训练阶段 ---
    print("Start Training...")
    epochs = 10 # 也可以改成 20, 50
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for i, (low, high, _) in enumerate(train_loader):
            low, high = low.to(device), high.to(device)
            
            optimizer.zero_grad()
            R, L, output = model(low)
            loss = criterion(R, L, output, high)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

        torch.save(model.state_dict(), 'retinex_model.pth')
    
    print(">>> 模型训练完成，已保存为 retinex_model.pth <<<")

    print("Start Evaluating on first 5 images...")
    model.eval()
    
    with torch.no_grad():
        count = 0
        for low, high, filename in test_loader:
            if count >= 5: break # 只测5张
            low = low.to(device)
            _, _, enhanced = model(low)
            
            enhanced_np = enhanced.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255.0
            enhanced_np = np.clip(enhanced_np, 0, 255).astype(np.uint8)
            
            save_path = os.path.join('./results', filename[0])
            Image.fromarray(enhanced_np).save(save_path)
            print(f"Saved result: {save_path}")
            count += 1

if __name__ == "__main__":
    main()