import os
import cv2
import torch
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader, Dataset
from albumentations import Compose, HorizontalFlip, ShiftScaleRotate, Resize, Normalize
from albumentations.pytorch import ToTensorV2
from tqdm.notebook import tqdm

# --- CONFIGURATION ---
# ✅ FIXED PATH FOR KAGGLE
DATA_DIR = '/kaggle/input/desert-segmentation-data/Dataset_Lite' 

CLASSES = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 8
EPOCHS = 20
LR = 0.0001

# --- 1. DATASET CLASS ---
class DesertDataset(Dataset):
    def __init__(self, root_dir, classes, augmentation=None):
        self.root_dir = root_dir
        self.class_values = classes
        self.augmentation = augmentation

        # Robust folder finding
        img_path = os.path.join(root_dir, "images")
        if not os.path.exists(img_path):
             for root, dirs, files in os.walk(root_dir):
                if "images" in dirs:
                    img_path = os.path.join(root, "images")
                    break
        
        if not os.path.exists(img_path):
             raise FileNotFoundError(f"CRITICAL ERROR: Could not find 'images' folder in {root_dir}")

        self.images = os.listdir(img_path)
        self.img_folder_path = img_path 
        self.mask_folder_path = img_path.replace("images", "masks")

    def __getitem__(self, i):
        img_name = self.images[i]
        img_path = os.path.join(self.img_folder_path, img_name)
        
        # Try .png for mask
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(self.mask_folder_path, mask_name)

        # Load Image (RGB)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # --- CRITICAL FIX: Read as 16-bit (-1) ---
        mask = cv2.imread(mask_path, -1) 
        
        if mask is None:
             mask_path = os.path.join(self.mask_folder_path, img_name)
             mask = cv2.imread(mask_path, -1)

        # One-Hot Encoding
        masks = [(mask == v) for v in self.class_values]
        mask = np.stack(masks, axis=-1).astype('float')

        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']

        return image, mask

    def __len__(self):
        return len(self.images)

# --- 2. AUGMENTATION ---
def get_training_augmentation():
    return Compose([
        Resize(512, 512),
        HorizontalFlip(p=0.5),
        ShiftScaleRotate(scale_limit=0.1, rotate_limit=15, shift_limit=0.1, p=0.5),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(transpose_mask=True)
    ])

def get_validation_augmentation():
    return Compose([
        Resize(512, 512),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(transpose_mask=True)
    ])

# --- 3. TRAINING FUNCTION ---
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(loader, desc="Training")
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    return running_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    iou_score = 0.0
    
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            running_loss += loss.item()

            tp, fp, fn, tn = smp.metrics.get_stats(outputs, masks.long(), mode='multilabel', threshold=0.5)
            iou_score += smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro")

    return running_loss / len(loader), iou_score / len(loader)

# --- 4. MAIN SETUP ---
if __name__ == '__main__':
    print(f"Dataset Path: {DATA_DIR}")
    print(f"Device: {DEVICE}")

    # Initialize Model
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=len(CLASSES),
        activation='softmax' 
    ).to(DEVICE)

    loss_fn = smp.losses.DiceLoss(mode='multilabel')
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Load Data
    train_ds = DesertDataset(os.path.join(DATA_DIR, 'train'), CLASSES, get_training_augmentation())
    val_ds = DesertDataset(os.path.join(DATA_DIR, 'val'), CLASSES, get_validation_augmentation())

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    valid_loader = DataLoader(val_ds, batch_size=BATCH_SIZE//2, shuffle=False, num_workers=2)

    best_iou = 0.0
    history = []
    
    print("Starting Training...")
    
    for i in range(EPOCHS):
        print(f'\nEpoch: {i+1}/{EPOCHS}')
        
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, DEVICE)
        valid_loss, valid_iou = validate(model, valid_loader, loss_fn, DEVICE)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {valid_loss:.4f} | Val IoU: {valid_iou:.4f}")

        history.append({
            'epoch': i + 1,
            'train_loss': train_loss,
            'valid_loss': valid_loss,
            'valid_iou': valid_iou
        })
        pd.DataFrame(history).to_csv('training_log.csv', index=False)

        if valid_iou > best_iou:
            best_iou = valid_iou
            torch.save(model, 'best_model.pth')
            print('🏆 Model Saved!')

    print(f"Done! Best IoU: {best_iou}")