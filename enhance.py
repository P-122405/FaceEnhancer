import os
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

# Paths
input_dir = Path("input")
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

# Settings
scale = 2  # upscale factor
save_side_by_side = True  # save original + enhanced

# Function to sharpen image using OpenCV
def sharpen(image):
    kernel = np.array([[0,-1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)

# Function to upscale image using OpenCV
def upscale(image, scale):
    height, width = image.shape[:2]
    return cv2.resize(image, (width*scale, height*scale), interpolation=cv2.INTER_CUBIC)

# Process each image in input folder
for img_file in tqdm(list(input_dir.glob("*.*"))):
    # Read image
    img = cv2.imread(str(img_file))
    if img is None:
        continue

    # Upscale
    sr_img = upscale(img, scale)

    # Sharpen
    sr_img = sharpen(sr_img)

    # Save result
    if save_side_by_side:
        # Resize original image to match upscaled height
        img_resized = cv2.resize(img, (sr_img.shape[1], sr_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        combined = np.hstack((img_resized, sr_img))
        out_path = output_dir / f"{img_file.stem}_enhanced.png"
        cv2.imwrite(str(out_path), combined)
    else:
        out_path = output_dir / f"{img_file.stem}_enhanced.png"
        cv2.imwrite(str(out_path), sr_img)

print("✅ Enhancement complete! Check the output folder.")
