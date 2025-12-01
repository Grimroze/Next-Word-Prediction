# Import required libraries
import requests
import re
import numpy as np
from nltk.tokenize import RegexpTokenizer
from pathlib import Path
import json
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import pickle

# 1) Download dataset (Project Gutenberg - The Adventures of Sherlock Holmes)
url = "https://www.gutenberg.org/files/1661/1661-0.txt"
out_path = Path("1661-0.txt")
if not out_path.exists():
    print("Downloading dataset...")
    r = requests.get(url)
    r.encoding = 'utf-8'
    out_path.write_text(r.text, encoding='utf-8')
    print("Saved to", out_path)
else:
    print("Dataset already present:", out_path)

# 2) Load and perform basic cleaning
text = out_path.read_text(encoding='utf-8')
text = text.lower()

# 3) Remove Project Gutenberg header/footer (optional but recommended)
start_marker = "*** start of the project gutenberg ebook"
end_marker = "*** end of the project gutenberg ebook"
sidx = text.find(start_marker)
eidx = text.find(end_marker)
if sidx != -1 and eidx != -1:
    text = text[sidx+len(start_marker):eidx]

# 4) Tokenize into words (keep only alphabetic words)
tokenizer = RegexpTokenizer(r"[a-z]+")
words = tokenizer.tokenize(text)
print("Total words:", len(words))
unique_words = np.unique(words)
print("Vocab size:", unique_words.shape[0])

# 5) Save words list and vocab mapping for later
Path("preprocessed").mkdir(exist_ok=True)
json.dump(words, open("preprocessed/words_list.json","w"))
json.dump(unique_words.tolist(), open("preprocessed/vocab_list.json","w"))
print("Preprocessing done.")

# ---- Model Training Section ----

# Load processed word list
words = json.load(open("preprocessed/words_list.json"))

# 6) Create text list with sliding window of WORD_LEN+1
WORD_LEN = 5
texts = []
for i in range(len(words) - WORD_LEN):
    seq = words[i:i+WORD_LEN+1] # last word is target
    texts.append(" ".join(seq))
print("Total sequences:", len(texts))

# 7) Separate input (X) and output (y)
X_texts = [ " ".join(t.split()[:WORD_LEN]) for t in texts ]
y_words = [ t.split()[WORD_LEN] for t in texts ]

# 8) Tokenize using Keras Tokenizer
tokenizer = Tokenizer(oov_token=None)
tokenizer.fit_on_texts(X_texts + y_words)
vocab_size = len(tokenizer.word_index) + 1
print("Vocab size:", vocab_size)

# 9) Convert X and y to sequences/arrays
X_seq = tokenizer.texts_to_sequences(X_texts)
X = np.array(X_seq)
y_seq = tokenizer.texts_to_sequences(y_words)
y = np.array([item[0] if len(item)>0 else 0 for item in y_seq])

# 10) Train/validation split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42)

# 11) Prepare targets as one-hot vectors
from tensorflow.keras.utils import to_categorical
y_train_cat = to_categorical(y_train, num_classes=vocab_size)
y_val_cat = to_categorical(y_val, num_classes=vocab_size)

# 12) Build model: Embedding -> LSTM -> Dense
model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=128, input_length=WORD_LEN))
model.add(LSTM(128))
model.add(Dense(vocab_size, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer=Adam(1e-3), metrics=['accuracy'])
model.summary()

# 13) Train model
history = model.fit(X_train, y_train_cat, validation_data=(X_val, y_val_cat), batch_size=256, epochs=10)

# 14) Save model and tokenizer
model.save("tokenizer_embedding_next_word.h5")
pickle.dump(history.history, open("embed_history.p","wb"))
pickle.dump(tokenizer, open("tokenizer.pkl","wb"))

# 15) Prepare index-to-word dictionary for decoding predictions
index_to_word = {v: k for k, v in tokenizer.word_index.items()}
index_to_word[0] = "" # if needed

# 16) Define prediction function
def predict_next_words(seed_text, top_k=5):
    seed_tokens = tokenizer.texts_to_sequences([seed_text])[0]
    # pad or trim to WORD_LEN
    if len(seed_tokens) < WORD_LEN:
        seed_tokens = [0]*(WORD_LEN - len(seed_tokens)) + seed_tokens
    else:
        seed_tokens = seed_tokens[-WORD_LEN:]
    x = np.array([seed_tokens])
    preds = model.predict(x, verbose=0)[0] # probs over vocab
    # get top k indices
    top_indices = preds.argsort()[-top_k:][::-1]
    return [(index_to_word.get(idx, ""), float(preds[idx])) for idx in top_indices]

# Example usage
print(predict_next_words("it is not a lack", top_k=5))
