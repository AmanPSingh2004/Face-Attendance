import pandas as pd
import numpy as np

import tensorflow as tf
from tensorflow.keras import Sequential

from tensorflow.keras.layers import Embedding, LSTM, Dense


SEQ_LEN = 30

text = """
there is a cat on the mat
there is a dog on the rug
there is a cat and there is a dog.
I am going to eat. I am going to eat the food.
yes.
No.

"""

tokenizer = tf.keras.preprocessing.text.Tokenizer(oov_token="<OOV>")


tokenizer.fit_on_texts([text])

word_index = tokenizer.word_index
print(word_index)
vocab_size = len(word_index) + 1

tokens = tokenizer.texts_to_sequences([text])[0]

print(tokens)

X, y = [], []


for i in range(SEQ_LEN, len(tokens)):
    X.append(tokens[i-SEQ_LEN:i])
    y.append(tokens[i])

X = tf.constant(X)                 # shape: (num_samples, SEQ_LEN)
y = tf.constant(y)


model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=64, input_length=SEQ_LEN),
    LSTM(128),
    Dense(vocab_size, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X, y, epochs=20, batch_size=32)


def predict_next_word(sentence: str):
    seq = tokenizer.texts_to_sequences([sentence])[0]
    # keep only last SEQ_LEN tokens, pad if shorter
    seq = seq[-SEQ_LEN:]
    seq = tf.keras.preprocessing.sequence.pad_sequences([seq], maxlen=SEQ_LEN, padding="pre")

    probs = model.predict(seq, verbose=0)[0]
    next_id = int(np.argmax(probs))
    next_word = tokenizer.index_word.get(next_id, "<UNK>")
    return next_word

sentence = "there is"
print("Next word:", predict_next_word(sentence))