# utils.py

import os
import numpy as np
import string
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_captions(filename):
    captions = {}
    with open(filename, 'r') as f:
        for line in f:
            tokens = line.strip().split('\t')
            image_id = tokens[0].split('#')[0]
            caption = tokens[1]

            if image_id not in captions:
                captions[image_id] = []
            captions[image_id].append(clean_text(caption))
    return captions

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return 'startseq ' + text + ' endseq'

def create_tokenizer(captions):
    lines = []
    for key in captions:
        lines.extend(captions[key])
    tokenizer = Tokenizer(num_words=5000, oov_token="<unk>")
    tokenizer.fit_on_texts(lines)
    return tokenizer

def max_length(captions):
    return max(len(c.split()) for key in captions for c in captions[key])