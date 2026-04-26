import numpy as np
import pickle
import os
import tensorflow as tf

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input, VGG16

# -----------------------------
# PATHS
# -----------------------------
MODEL_PATH = "models/caption_model.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"
IMAGE_DIR = "dataset/Flickr8k_Dataset"

# -----------------------------
# LOAD MODEL
# -----------------------------
print("[INFO] Loading caption model...")
model = load_model(MODEL_PATH, compile=False)

# -----------------------------
# LOAD TOKENIZER
# -----------------------------
tokenizer = pickle.load(open(TOKENIZER_PATH, "rb"))
MAX_LENGTH = 34

index_word = {v: k for k, v in tokenizer.word_index.items()}

def idx_to_word(idx):
    return index_word.get(idx)

# -----------------------------
# LOAD CNN (OPTIMIZED ONCE)
# -----------------------------
print("[INFO] Loading CNN model (optimized)...")

base_model = VGG16(weights="imagenet")
cnn_model = Model(
    inputs=base_model.input,
    outputs=base_model.get_layer("fc2").output
)

cnn_model.trainable = False

# -----------------------------
# FEATURE EXTRACTION (FAST)
# -----------------------------
def extract_feature(image_path):
    image = load_img(image_path, target_size=(224, 224))
    image = img_to_array(image)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)

    feature = cnn_model(image, training=False)
    return feature.numpy().flatten()

# -----------------------------
# FAST BEAM SEARCH
# -----------------------------
def generate_caption_beam(model, photo, max_length, beam_width=3):

    start_token = tokenizer.word_index["startseq"]
    end_token = tokenizer.word_index["endseq"]

    sequences = [([start_token], 0.0)]

    for _ in range(max_length):

        all_candidates = []

        for seq, score in sequences:

            if seq[-1] == end_token:
                all_candidates.append((seq, score))
                continue

            padded = pad_sequences([seq], maxlen=max_length, padding="post")
            yhat = model.predict([np.array([photo]), padded], verbose=0)[0]

            # prevent repetition explosion
            yhat = np.log(yhat + 1e-10)

            # top-k selection (FAST)
            top_k = np.argpartition(yhat, -beam_width)[-beam_width:]

            for idx in top_k:
                prob = np.exp(yhat[idx])

                new_seq = seq + [idx]
                new_score = score - np.log(prob + 1e-10)

                all_candidates.append((new_seq, new_score))

        # keep best sequences
        sequences = sorted(all_candidates, key=lambda x: x[1])[:beam_width]

        # stop if all finished
        if all(s[0][-1] == end_token for s in sequences):
            break

    best_seq = sequences[0][0]

    caption = []
    prev_word = None

    for idx in best_seq:
        word = idx_to_word(idx)

        if word == "endseq":
            break

        if word and word != "startseq" and word != prev_word:
            caption.append(word)

        prev_word = word

    return " ".join(caption)

# -----------------------------
# MAIN LOOP
# -----------------------------
if __name__ == "__main__":

    print("\n==============================")
    print(" IMAGE CAPTION GENERATOR")
    print("==============================")

    while True:

        user_input = input(
            "\nEnter image name / path\n"
            "or 'random'\n"
            "or 'exit'\n>> "
        ).strip()

        if user_input.lower() == "exit":
            break

        # RANDOM IMAGE
        if user_input.lower() == "random":
            images = [
                img for img in os.listdir(IMAGE_DIR)
                if img.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            image_name = np.random.choice(images)
            image_path = os.path.join(IMAGE_DIR, image_name)

            print(f"[INFO] Random image: {image_name}")

        else:
            image_path = user_input
            if not os.path.exists(image_path):
                image_path = os.path.join(IMAGE_DIR, user_input)

        if not os.path.exists(image_path):
            print("[ERROR] Image not found")
            continue

        print("[INFO] Processing image...")

        photo = extract_feature(image_path)

        caption = generate_caption_beam(model, photo, MAX_LENGTH)

        print("\nGenerated Caption:")
        print(">>", caption)