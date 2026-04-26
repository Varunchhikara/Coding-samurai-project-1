# train.py

import os
import numpy as np
import pickle
import tensorflow as tf
import config
print("[DEBUG] CONFIG FILE USED:", config.__file__)
print("[DEBUG] DATASET_PATH:", config.DATASET_PATH)
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from utils import load_captions, create_tokenizer
from model import build_model
from config import *

# =============================
# SETTINGS
# =============================
FEATURE_CACHE = "models/features.pkl"
MODEL_PATH = "models/caption_model.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"
BATCH_SIZE = 32

os.makedirs("models", exist_ok=True)

# =============================
# 🔥 HARD DATASET VALIDATION (IMPORTANT FIX)
# =============================
DATASET_PATH = os.path.abspath(DATASET_PATH)

print("\n[DEBUG] FINAL DATASET PATH:", DATASET_PATH)

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"[ERROR] Dataset path does not exist: {DATASET_PATH}")

# Count images BEFORE training
all_images = [
    f for f in os.listdir(DATASET_PATH)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print(f"[INFO] Dataset images found: {len(all_images)}")

if len(all_images) < 5000:
    raise ValueError(
        f"[ERROR] Dataset too small ({len(all_images)} images). "
        "You are likely using subset folder!"
    )

# =============================
# FEATURE EXTRACTION
# =============================
def extract_features(directory, cnn_model):
    features = {}

    image_files = [
        f for f in os.listdir(directory)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"[INFO] Found images for feature extraction: {len(image_files)}")

    for img_name in image_files:
        img_path = os.path.join(directory, img_name)

        try:
            image = load_img(img_path, target_size=(224, 224))
            image = img_to_array(image)
            image = preprocess_input(image)
            image = np.expand_dims(image, axis=0)

            feature = cnn_model.predict(image, verbose=0)
            features[img_name] = feature.flatten()

        except Exception as e:
            print(f"[WARNING] Skipping {img_name}: {e}")

    print(f"[INFO] Features extracted: {len(features)} images")
    return features


# =============================
# DATA GENERATOR
# =============================
def data_generator(captions, features, tokenizer, max_length, vocab_size):
    for key, desc_list in captions.items():

        if key not in features:
            continue

        feature = features[key]

        for desc in desc_list:
            seq = tokenizer.texts_to_sequences([desc])[0]

            for i in range(1, len(seq)):
                in_seq, out_seq = seq[:i], seq[i]

                in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                out_seq = to_categorical(out_seq, num_classes=vocab_size)

                yield ((feature, in_seq), out_seq)


# =============================
# MAIN PIPELINE
# =============================
print("[INFO] Loading captions...")
captions = load_captions(CAPTION_PATH)

print("[INFO] Creating tokenizer...")
tokenizer = create_tokenizer(captions)
vocab_size = len(tokenizer.word_index) + 1

pickle.dump(tokenizer, open(TOKENIZER_PATH, "wb"))

print(f"[INFO] Vocabulary size: {vocab_size}")

print("[INFO] Building model...")
model, cnn_model = build_model(vocab_size, MAX_LENGTH)

# =============================
# FORCE FEATURE REBUILD
# =============================
print("[INFO] Removing old cache (if exists)...")
if os.path.exists(FEATURE_CACHE):
    os.remove(FEATURE_CACHE)

print("[INFO] Extracting features from FULL dataset...")
features = extract_features(DATASET_PATH, cnn_model)

pickle.dump(features, open(FEATURE_CACHE, "wb"))

# =============================
# TRAINING PREP
# =============================
print("[INFO] Preparing training data...")

valid_keys = [k for k in captions if k in features]

total_sequences = sum(len(captions[k]) for k in valid_keys)
steps = max(1, total_sequences // BATCH_SIZE)

print(f"[INFO] Total sequences: {total_sequences}")
print(f"[INFO] Steps per epoch: {steps}")

dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(captions, features, tokenizer, MAX_LENGTH, vocab_size),
    output_signature=(
        (
            tf.TensorSpec(shape=(4096,), dtype=tf.float32),
            tf.TensorSpec(shape=(MAX_LENGTH,), dtype=tf.int32),
        ),
        tf.TensorSpec(shape=(vocab_size,), dtype=tf.float32),
    )
)

dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# =============================
# TRAINING
# =============================
print("\n[INFO] Training started...\n")

model.fit(
    dataset,
    epochs=EPOCHS,
    steps_per_epoch=steps,
    verbose=1
)

# =============================
# SAVE MODEL
# =============================
print("[INFO] Saving model...")

model.save(MODEL_PATH)

print("[SUCCESS] Training completed successfully!")