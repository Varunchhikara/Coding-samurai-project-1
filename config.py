# config.py

IMAGE_SIZE = 224

# 🔥 DO NOT hardcode small vocab
# keep dynamic from tokenizer
VOCAB_SIZE = None  

MAX_LENGTH = 34

EMBEDDING_DIM = 256
LSTM_UNITS = 256

BATCH_SIZE = 32

# 🔥 IMPORTANT
EPOCHS = 45  # (30–50 recommended)

# 🔥 FULL DATASET (NOT subset)
DATASET_PATH = "dataset/Flickr8k_Dataset/"
CAPTION_PATH = "dataset/Flickr8k_text/fixed.txt"