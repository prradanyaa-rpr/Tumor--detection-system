# ================================
# 🧠 NeuroScan AI - GPU Training
# ================================

import os
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split

# ================================
# 🚀 GPU CHECK + OPTIMIZATION
# ================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f" GPU detected: {gpus}")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print(" No GPU detected, running on CPU")

# ================================
# ⚙️ CONFIG (GPU OPTIMIZED)
# ================================
IMG_SIZE = 128        # smaller = faster
BATCH_SIZE = 16       # bigger batch for GPU
EPOCHS = 15           # enough for good demo

IMAGE_PATH = "dataset/images/*"
MASK_PATH  = "dataset/masks/*"

# ================================
# 📥 LOAD DATA
# ================================
def load_data():
    image_paths = sorted(glob(IMAGE_PATH))
    mask_paths  = sorted(glob(MASK_PATH))

    images = []
    masks  = []

    print("📂 Loading dataset...")

    for img_path, mask_path in tqdm(zip(image_paths, mask_paths), total=len(image_paths)):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=-1)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        mask = (mask > 127).astype(np.float32)
        mask = np.expand_dims(mask, axis=-1)

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)

X, Y = load_data()

# ================================
# 🔀 TRAIN / VALIDATION SPLIT
# ================================
X_train, X_val, Y_train, Y_val = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

print(f"Train: {X_train.shape}, Val: {X_val.shape}")

# ================================
# ⚡ DATA PIPELINE (FASTER GPU FEED)
# ================================
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, Y_train))
train_dataset = train_dataset.shuffle(500).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_tensor_slices((X_val, Y_val))
val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ================================
# 🧠 U-NET MODEL
# ================================
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x

def encoder_block(x, filters):
    c = conv_block(x, filters)
    p = layers.MaxPooling2D()(c)
    return c, p

def decoder_block(x, skip, filters):
    x = layers.UpSampling2D()(x)
    x = layers.Concatenate()([x, skip])
    x = conv_block(x, filters)
    return x

def build_unet():
    inputs = layers.Input((IMG_SIZE, IMG_SIZE, 1))

    c1, p1 = encoder_block(inputs, 64)
    c2, p2 = encoder_block(p1, 128)
    c3, p3 = encoder_block(p2, 256)
    c4, p4 = encoder_block(p3, 512)

    bridge = conv_block(p4, 1024)

    d1 = decoder_block(bridge, c4, 512)
    d2 = decoder_block(d1, c3, 256)
    d3 = decoder_block(d2, c2, 128)
    d4 = decoder_block(d3, c1, 64)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(d4)

    return Model(inputs, outputs)

model = build_unet()
model.summary()

# ================================
# 🎯 LOSS + METRICS
# ================================
def dice_loss(y_true, y_pred):
    smooth = 1e-7
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - ((2. * intersection + smooth) /
                (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth))

def dice_coef(y_true, y_pred):
    smooth = 1e-7
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )

model.compile(
    optimizer="adam",
    loss=dice_loss,
    metrics=[dice_coef, "accuracy"]
)

# ================================
# 🏋️ TRAINING
# ================================
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "unet_model.h5",
        save_best_only=True,
        monitor="val_loss",
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1
    )
]

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# ================================
# 💾 SAVE MODEL
# ================================
model.save("unet_model_final.h5")

print("Training complete (GPU). Model saved.")