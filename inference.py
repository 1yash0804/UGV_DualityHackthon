import torch
import cv2
import os
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- CONFIGURATION ---
# 1. Path to your saved model
MODEL_PATH = 'best_model.pth'

# 2. Path to the NEW images they give you tomorrow
# (Create a folder named 'test_data' and put the new images there)
INPUT_FOLDER = 'test_data' 

# 3. Where to save the results
OUTPUT_FOLDER = 'test_predictions'

# 4. Same settings as training
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMAGE_SIZE = 512

# --- SETUP ---
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def get_inference_preprocessing():
    # Exact same normalization as training
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def colorize_mask(mask):
    # Paints the class IDs with distinct colors so humans can see them
    # Uses the "tab10" colormap (same as your report)
    cmap = plt.get_cmap('tab10')
    # Normalize 0-9 to 0.0-1.0 for the colormap
    mask_colored = cmap(mask / 10.0) 
    # Drop the alpha channel and convert to 0-255 BGR for OpenCV
    mask_colored = (mask_colored[:, :, :3] * 255).astype(np.uint8)
    return cv2.cvtColor(mask_colored, cv2.COLOR_RGB2BGR)

# --- MAIN INFERENCE LOOP ---
if __name__ == '__main__':
    print(f"🔄 Loading model from {MODEL_PATH}...")
    
    # Load model (handling the weights_only security warning if needed)
    try:
        model = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    except:
        model = torch.load(MODEL_PATH, map_location=DEVICE)
        
    model.eval()
    model.to(DEVICE)
    print("✅ Model loaded!")

    # Get list of images
    if not os.path.exists(INPUT_FOLDER):
        print(f"❌ Error: Create a folder named '{INPUT_FOLDER}' and put images inside.")
        exit()
        
    images = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"📂 Found {len(images)} images in '{INPUT_FOLDER}'")

    preprocess = get_inference_preprocessing()

    print("🚀 Starting prediction...")
    for img_name in tqdm(images):
        img_path = os.path.join(INPUT_FOLDER, img_name)
        
        # 1. Read Image
        image = cv2.imread(img_path)
        if image is None: continue
        original_shape = image.shape[:2] # Keep original size to resize back later if needed
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 2. Preprocess
        sample = preprocess(image=image)["image"]
        input_tensor = sample.unsqueeze(0).to(DEVICE)

        # 3. Predict
        with torch.no_grad():
            output = model(input_tensor)
            # Convert probabilities to Class IDs (0, 1, 2...)
            prediction_mask = output.argmax(dim=1).squeeze().cpu().numpy()

        # 4. Save the Result (Visual Version)
        # We colorize it so you can show it off. 
        # If judges want raw numbers, we can save 'prediction_mask' directly.
        visual_mask = colorize_mask(prediction_mask)
        
        # Optional: Resize mask back to original image size?
        # visual_mask = cv2.resize(visual_mask, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_NEAREST)

        save_path = os.path.join(OUTPUT_FOLDER, f"pred_{img_name}")
        cv2.imwrite(save_path, visual_mask)

    print(f"\n✅ Done! Check the '{OUTPUT_FOLDER}' folder for your results.")