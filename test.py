import os
import cv2
import torch
from utils import colorize_mask

MODEL_PATH = './best_model.pth'
TEST_DIR = './dataset/testImages'
OUTPUT_DIR = './output_predictions'

def run_inference():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Train first!")
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = torch.load(MODEL_PATH, map_location=device)
    model.eval()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Mock loop for structure
    if os.path.exists(TEST_DIR):
        for f in os.listdir(TEST_DIR):
            if f.endswith('.jpg'):
                print(f"Processing {f}...")
                # Logic would go here
    else:
        print(" Test folder not found.")

if __name__ == "__main__":
    run_inference()