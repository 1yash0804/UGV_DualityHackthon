import os
import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader, Dataset
from albumentations import Compose, Resize, HorizontalFlip
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# --- CONFIG ---
DATA_DIR = './dataset'
CLASSES = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 8
EPOCHS = 20

# --- DATASET ---
class DesertDataset(Dataset):
    def __init__(self, root_dir, classes, augmentation=None):
        self.root_dir = root_dir
        self.class_values = classes
        self.augmentation = augmentation
        
        self.img_path = os.path.join(root_dir, 'train', 'images')
        self.mask_path = os.path.join(root_dir, 'train', 'masks')

        # Fallback to empty list if data isn't present (for GitHub repo structure)
        if os.path.exists(self.img_path):
            self.images = [f for f in os.listdir(self.img_path) if f.endswith(('.jpg', '.png'))]
        else:
            self.images = []

    def __getitem__(self, i):
        img_name = self.images[i]
        img_full = os.path.join(self.img_path, img_name)
        mask_name = img_name.replace('.jpg', '.png')
        mask_full = os.path.join(self.mask_path, mask_name)
        
        if not os.path.exists(mask_full): 
            mask_full = os.path.join(self.mask_path, img_name)

        image = cv2.imread(img_full)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_full, 0)
        
        masks = [(mask == v) for v in self.class_values]
        mask = np.stack(masks, axis=-1).astype('float')

        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']
        return image, mask

    def __len__(self):
        return len(self.images)

def get_aug():
    return Compose([Resize(512, 512), HorizontalFlip(p=0.5), ToTensorV2()])

# --- TRAINING LOOP ---
def train_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss = 0
    loop = tqdm(loader, desc="Training")
    for img, msk in loop:
        img, msk = img.to(DEVICE), msk.to(DEVICE)
        optimizer.zero_grad()
        out = model(img)
        loss = loss_fn(out, msk)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

if __name__ == '__main__':
    print(f"Initializing on {DEVICE}...")
    model = smp.Unet('resnet34', encoder_weights='imagenet', classes=len(CLASSES), activation='softmax').to(DEVICE)
    loss_fn = smp.losses.DiceLoss(mode='multilabel')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    
    # Check if data exists before running
    if os.path.exists(os.path.join(DATA_DIR, 'train')):
        ds = DesertDataset(DATA_DIR, CLASSES, get_aug())
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
        for i in range(EPOCHS):
            print(f"Epoch {i+1}")
            train_epoch(model, loader, optimizer, loss_fn)
    else:
        print("Data folder not found.")