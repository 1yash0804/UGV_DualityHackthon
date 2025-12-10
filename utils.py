import numpy as np

# Color Palette for visualization
PALETTE = {
    0: [0, 255, 0],     # Trees
    1: [0, 128, 0],     # Bushes
    2: [255, 255, 0],   # Grass
    3: [128, 128, 0],   # Dry Bushes
    4: [255, 0, 0],     # Clutter/Obstacles
    5: [255, 0, 255],   # Flowers
    6: [139, 69, 19],   # Logs
    7: [128, 128, 128], # Rocks
    8: [238, 214, 175], # Sandp
    9: [135, 206, 235]  # Sky
}

def colorize_mask(mask_array):
    h, w = mask_array.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in PALETTE.items():
        idx = (mask_array == class_id)
        color_mask[idx] = color
    return color_mask