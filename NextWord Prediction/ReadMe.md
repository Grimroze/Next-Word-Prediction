🎯 Next-Word Prediction — Tokenizer + Embedding + LSTM

A small, practical next-word prediction project using a word-level Tokenizer + Embedding + LSTM trained on The Adventures of Sherlock Holmes (Project Gutenberg).
Memory-efficient and easy to run in Colab / local machine — useful as a learning exercise before more advanced language models.

🔥 What it does

Given a short seed (context) of N words (default N = 5), the model predicts the most likely next words (top-k).
Includes:

data download & preprocessing (Gutenberg text)

tokenization → integer sequences

Embedding → LSTM → softmax over vocabulary

model saving, tokenizer saving, and a friendly predict_next_words() helper

🧰 Tech stack

Python 3.8+

TensorFlow / Keras

NLTK (for simple tokenization)

NumPy, requests, pathlib, pickle

(Optional) Colab GPU for faster training

🚀 Quick setup
# create venv (recommended)
python -m venv venv
source venv/bin/activate    # Mac/Linux
venv\Scripts\activate       # Windows

pip install -U pip
pip install tensorflow nltk requests numpy
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"  # if needed

📥 Files included / expected

NextWord.ipynb (notebook with full pipeline)

download_and_preprocess.py (download + tokenization)

tokenizer_embedding_next_word.py (model train & predict)

preprocessed/words_list.json (generated after preprocess)

tokenizer.pkl (saved tokenizer after training)

tokenizer_embedding_next_word.h5 (saved trained model)