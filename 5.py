# %%
!pip install segmentation_models_pytorch

# %%
"""
眼底图像血管分割 - 极致优化版本 (SMP + Albumentations + 5-Fold CV + TTA)
目标: Dice > 0.75+

主要改进:
1. 强大的预训练模型 (EfficientNet-B3 U-Net via segmentation_models_pytorch)
2. 专业级眼底图像增强 (Albumentations: CLAHE, Elastic, GridDistortion)
3. 5折交叉验证 (5-Fold CV) - 充分利用20张训练图
4. TTA (Test Time Augmentation)
5. 混合损失函数 (Dice + Focal)
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from sklearn.model_selection import KFold
from PIL import Image

# ==========================================
# 配置参数
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 2e-4
BATCH_SIZE = 4
NUM_EPOCHS = 100  # 增加轮数以适应强增强
IMAGE_HEIGHT = 512 # SMP模型通常喜欢32的倍数，512x512是标准
IMAGE_WIDTH = 512
NUM_FOLDS = 5     # 5折交叉验证

# Kaggle 平台路径配置
TRAIN_IMG_DIR = '/kaggle/input/test55/segmentation/train/image'
TRAIN_MASK_DIR = '/kaggle/input/test55/segmentation/train/label'
TEST_IMG_DIR = '/kaggle/input/test55/segmentation/test/image'

# 结果保存路径 (Kaggle 的输出目录是 /kaggle/working/)
PRED_SAVE_DIR = '/kaggle/working/image'
os.makedirs(PRED_SAVE_DIR, exist_ok=True)

# 确保结果可复现
def seed_everything(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

seed_everything()

# ==========================================
# 数据集与增强
# ==========================================
class FundusDataset(Dataset):
    def __init__(self, image_paths, mask_paths=None, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.mask_paths is not None:
            mask_path = self.mask_paths[index]
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # 增强
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            
            # Mask预处理: 0=背景, 1=血管
            # 确保mask是float且维度正确 [1, H, W]
            mask = mask.float() / 255.0
            mask = (mask > 0.5).float().unsqueeze(0)
            
            return image, mask
        else:
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
            return image, os.path.basename(img_path)

# 训练集增强策略 (强增强)
train_transform = A.Compose([
    A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
    # 几何变换
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
    
    # 弹性形变 (对血管分割非常有效)
    A.OneOf([
        A.GridDistortion(num_steps=5, distort_limit=0.05, p=1.0),
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0)
    ], p=0.3),
    
    # 颜色/对比度增强
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0), # 限制对比度自适应直方图均衡化，突出血管
    A.RandomBrightnessContrast(p=0.5),
    A.HueSaturationValue(p=0.3),
    
    # 归一化
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# 验证/测试集增强 (仅Resize和归一化)
val_transform = A.Compose([
    A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0), # 测试时也用CLAHE以保持分布一致
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# ==========================================
# 训练流程 (5-Fold CV)
# ==========================================
def train_model():
    # 准备数据路径 (使用os.walk或listdir获取绝对路径)
    # 这里根据当前目录结构调整
    if not os.path.exists(TRAIN_IMG_DIR):
        print(f"Error: Directory {TRAIN_IMG_DIR} not found!")
        return

    all_images = sorted([os.path.join(TRAIN_IMG_DIR, f) for f in os.listdir(TRAIN_IMG_DIR) if f.endswith('.jpg')])
    all_masks = sorted([os.path.join(TRAIN_MASK_DIR, f) for f in os.listdir(TRAIN_MASK_DIR) if f.endswith('.jpg')])
    
    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    
    # 损失函数: Dice + Focal
    dice_loss = smp.losses.DiceLoss(mode='binary')
    focal_loss = smp.losses.FocalLoss(mode='binary')
    
    def criterion(pred, target):
        return dice_loss(pred, target) + focal_loss(pred, target)

    # 开始交叉验证
    for fold, (train_idx, val_idx) in enumerate(kf.split(all_images)):
        print(f"\n{'='*20} Fold {fold+1}/{NUM_FOLDS} {'='*20}")
        
        # 划分数据
        train_img_paths = [all_images[i] for i in train_idx]
        train_mask_paths = [all_masks[i] for i in train_idx]
        val_img_paths = [all_images[i] for i in val_idx]
        val_mask_paths = [all_masks[i] for i in val_idx]
        
        train_ds = FundusDataset(train_img_paths, train_mask_paths, transform=train_transform)
        val_ds = FundusDataset(val_img_paths, val_mask_paths, transform=val_transform)
        
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
        
        # 初始化模型 (使用预训练权重的U-Net)
        model = smp.Unet(
            encoder_name="efficientnet-b3",        # 强大的backbone
            encoder_weights="imagenet",            # ImageNet预训练
            in_channels=3,
            classes=1,
        ).to(DEVICE)
        
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler()
        
        best_dice = 0.0
        
        for epoch in range(NUM_EPOCHS):
            model.train()
            train_loss = 0
            loop = tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch+1}", leave=False)
            
            for img, mask in loop:
                img = img.to(DEVICE)
                mask = mask.to(DEVICE)
                
                with torch.cuda.amp.autocast():
                    outputs = model(img)
                    loss = criterion(outputs, mask)
                
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                train_loss += loss.item()
                loop.set_postfix(loss=loss.item())
            
            scheduler.step()
            
            # 验证
            model.eval()
            val_dice = 0
            with torch.no_grad():
                for img, mask in val_loader:
                    img = img.to(DEVICE)
                    mask = mask.to(DEVICE)
                    outputs = model(img)
                    
                    # 计算Dice
                    pred = (outputs.sigmoid() > 0.5).float()
                    tp = (pred * mask).sum()
                    fp_fn = pred.sum() + mask.sum()
                    dice = (2 * tp + 1e-7) / (fp_fn + 1e-7)
                    val_dice += dice.item()
            
            val_dice /= len(val_loader)
            
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), f'best_model_fold_{fold}.pth')
                # print(f"Epoch {epoch+1}: New Best Dice: {best_dice:.4f}")
        
        print(f"Fold {fold+1} Finished. Best Dice: {best_dice:.4f}")

# ==========================================
# 预测与生成CSV (Ensemble + TTA)
# ==========================================
def predict_and_submit():
    if not os.path.exists(TEST_IMG_DIR):
        print(f"Error: Directory {TEST_IMG_DIR} not found!")
        return

    test_images = sorted([os.path.join(TEST_IMG_DIR, f) for f in os.listdir(TEST_IMG_DIR) if f.endswith('.jpg')])
    test_ds = FundusDataset(test_images, transform=val_transform)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    
    # 加载所有Fold的模型
    models = []
    print("Loading models...")
    for fold in range(NUM_FOLDS):
        model_path = f'best_model_fold_{fold}.pth'
        if os.path.exists(model_path):
            model = smp.Unet(
                encoder_name="efficientnet-b3",
                encoder_weights=None,
                in_channels=3,
                classes=1,
            ).to(DEVICE)
            model.load_state_dict(torch.load(model_path))
            model.eval()
            models.append(model)
        else:
            print(f"Warning: {model_path} not found. Skipping.")
    
    if not models:
        print("No models found. Please train first.")
        return

    print(f"\nStarting Prediction with Ensemble ({len(models)} models) & TTA...")
    
    for idx, (img, filename) in enumerate(tqdm(test_loader)):
        img = img.to(DEVICE)
        
        # Ensemble Prediction
        fold_preds = []
        for model in models:
            # TTA: 原图 + 水平翻转 + 垂直翻转
            # 1. 原图
            with torch.no_grad():
                p1 = model(img).sigmoid()
            
            # 2. HFlip
            img_hf = torch.flip(img, [3])
            with torch.no_grad():
                p2 = torch.flip(model(img_hf).sigmoid(), [3])
                
            # 3. VFlip
            img_vf = torch.flip(img, [2])
            with torch.no_grad():
                p3 = torch.flip(model(img_vf).sigmoid(), [2])
            
            avg_p = (p1 + p2 + p3) / 3.0
            fold_preds.append(avg_p)
        
        # Average across folds
        final_pred = torch.stack(fold_preds).mean(dim=0)
        final_mask = (final_pred > 0.5).float().cpu().numpy()[0, 0]
        
        # 后处理: 移除小连通域
        final_mask_uint = (final_mask * 255).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(final_mask_uint, connectivity=8)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < 20: # 移除小于20像素的噪点
                final_mask_uint[labels == i] = 0
        
        # Resize回512x512 (如果模型输出不是512)
        if final_mask_uint.shape != (512, 512):
             final_mask_uint = cv2.resize(final_mask_uint, (512, 512), interpolation=cv2.INTER_NEAREST)

        # 保存图片 (血管=255, 背景=0)
        save_path = os.path.join(PRED_SAVE_DIR, filename[0])
        cv2.imwrite(save_path, final_mask_uint)

    print("Generating submission.csv...")
    
    names = sorted([f for f in os.listdir(PRED_SAVE_DIR) if f.endswith('.jpg')],
                   key=lambda x: int(x.split('.')[0]))
    rles = []
    for name in tqdm(names):
        path = os.path.join(PRED_SAVE_DIR, name)
        img = Image.open(path).convert('L').resize((512, 512), Image.Resampling.NEAREST)
        arr = np.array(img)
        
        arr[arr > 0] = 1
        
        dots = np.where(arr.flatten() == 1)[0]
        run_lengths = []
        prev = -2
        for b in dots:
            if (b > prev + 1):
                run_lengths.extend((b + 1, 0))
            run_lengths[-1] += 1
            prev = b
        rles.append(' '.join([str(r) for r in run_lengths]))
        
    ids = [int(n.split('.')[0]) for n in names]
    df = pd.DataFrame({'Id': ids, 'Predicted': rles})
    df.to_csv('/kaggle/working/submission.csv', index=False)
    print("Done! submission.csv saved to /kaggle/working/submission.csv")

if __name__ == "__main__":
    train_model()
    predict_and_submit()



