import os
import shutil

source = "archive (1)/kaggle_3m"
img_dest = "dataset/images"
mask_dest = "dataset/masks"

os.makedirs(img_dest, exist_ok=True)
os.makedirs(mask_dest, exist_ok=True)

for root, dirs, files in os.walk(source):
    for file in files:
        if file.endswith(".tif"):
            full_path = os.path.join(root, file)

            if "_mask" in file:
                shutil.copy(full_path, os.path.join(mask_dest, file))
            else:
                shutil.copy(full_path, os.path.join(img_dest, file))

print(" Done separating images and masks!")