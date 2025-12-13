import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
import os

# --- CONFIGURATION ---
LOG_FILE = 'training_log.csv'
OUTPUT_ACCURACY = 'final_accuracy_graph.png'
OUTPUT_LOSS = 'final_loss_graph.png'

# --- CLEANER FUNCTION ---
def clean_tensor_value(x):
    try:
        x = str(x)
        match = re.search(r"[-+]?\d*\.\d+|\d+", x)
        if match:
            return float(match.group())
        return float(x)
    except:
        return 0.0

# --- MAIN SCRIPT ---
if not os.path.exists(LOG_FILE):
    print(f"❌ Error: Could not find {LOG_FILE} in this folder.")
    print("👉 Please download 'training_log.csv' from Kaggle and drag it here.")
else:
    print(f"READING: {LOG_FILE}...")
    df = pd.read_csv(LOG_FILE)

    # Clean data
    df['valid_iou'] = df['valid_iou'].apply(clean_tensor_value)
    df['train_loss'] = df['train_loss'].apply(clean_tensor_value)
    df['valid_loss'] = df['valid_loss'].apply(clean_tensor_value)

    # --- GRAPH 1: ACCURACY ---
    plt.figure(figsize=(10, 6))
    plt.plot(df['epoch'], df['valid_iou'], label='Validation IoU', marker='o', color='green', linewidth=2)
    plt.title(f'Model Accuracy (Peak: {df["valid_iou"].max()*100:.2f}%)', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('IoU Score', fontsize=12)
    plt.grid(True, alpha=0.5)
    plt.xticks(np.arange(1, len(df) + 1, 1)) # Integer ticks
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_ACCURACY, dpi=300) # SAVE AS PNG
    print(f"✅ Saved: {OUTPUT_ACCURACY}")

    # --- GRAPH 2: LOSS ---
    plt.figure(figsize=(10, 6))
    plt.plot(df['epoch'], df['train_loss'], label='Train Loss', marker='o', color='orange', linewidth=2)
    plt.plot(df['epoch'], df['valid_loss'], label='Validation Loss', marker='o', color='red', linewidth=2)
    plt.title('Training vs Validation Loss', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, alpha=0.5)
    plt.xticks(np.arange(1, len(df) + 1, 1)) # Integer ticks
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_LOSS, dpi=300) # SAVE AS PNG
    print(f"✅ Saved: {OUTPUT_LOSS}")

    print("\n🎉 DONE! Check your folder for the PNG images.")