import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense
import numpy as np
import re

#  step - 1 
# load the dataset
df = pd.read_csv(r"C:\Users\Priya Bhaskar\OneDrive\Documents\project_4_news_classification\news_classification\data\Fake.csv")
df['combined_text'] = df['title'].astype(str) + " " + df['text'].astype(str)

print(df)

def clean_text(text: str):
    text = text.lower()
    # remove html pattern
    text = re.sub(pattern=r'http\S+|www\S+|https\S+', repl='', string=text)
    text = re.sub(pattern=r'&\w+', repl='', string=text)
    # remove the special characters
    text = re.sub(pattern=r'[^a-zA-Z\s]', repl=' ', string=text)
    # remove the multiple white spaces
    text = re.sub(pattern=r'\s+', repl=" ", string=text)
    return text

df['combined_text'] = df['combined_text'].apply(func=clean_text)

X = df['combined_text']
y = df['subject']
print(df['combined_text'][0])








# step 2:
# target column has 6 unique classes. so apply encoding technique to convert them into numbers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
num_classes = len(label_encoder.classes_)
print(num_classes)
print(label_encoder.classes_)
print(y_encoded)

# step 3
# tokeniztion on the features
tokenzier = Tokenizer(num_words=20000, oov_token="<OOV>")
tokenzier.fit_on_texts(X)
sequences = tokenzier.texts_to_sequences(X)
padded = pad_sequences(sequences, maxlen=300)
# step 4
X_train, X_test, y_train, y_test = train_test_split(padded, y_encoded, test_size=0.2, random_state=42)

# step 5
# Neural Network.
# understand the architecture.
# ANN neural network
# Input layer ---> Hidden layer1 ----> hidden layer 2 ----> output layer
model = Sequential(
    [
        #input layer
        Embedding(input_dim=20000, output_dim=128, input_length=300),
        # hidden layer 1
        GlobalAveragePooling1D(),
        # hidden layer 2
        Dense(64, activation="relu"),
        Dense(128, activation="relu"),
        # output layer
        Dense(num_classes, activation="softmax")

    ]
)



# step 6

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()






# step 7
history = model.fit(
    X_train, y_train, validation_split=0.2, epochs=10, batch_size=64,
)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"loss: {loss} ---- accuracy: {accuracy}")

sample_text = ["This past week saw one of the most colorful debates regarding the CNN and US mainstream media meltdown over the Russia-gate conspiracy.CrossTalk says:  Trust in the mainstream media is at an all-time low. But no one should be surprised and the media has itself to blame. This sad state of affairs is a self-inflicted wound and actually a conscious business model. The media no longer has an interest in reporting news   media today propagates ideology. Host Peter Lavele is CrossTalking with guests Eric Alterman (Senior Fellow at Center for American Progress), Patrick Henningsen (21st Century Wire), and Lionel (Lionel Media).  Watch:. READ MORE CNN FAKE NEWS AT: 21st Century Wire CNN FilesSUPPORT 21WIRE   SUBSCRIBE & BECOME A MEMBER @21WIRE.TV "]
seq = tokenzier.texts_to_sequences(sample_text)
pad = pad_sequences(seq, maxlen=300)

# step 8
pred = model.predict(pad)
predicted_class = label_encoder.classes_[np.argmax(pred)]

print("Predicted Subject: ", predicted_class)


import os
import pickle
os.makedirs("artifacts", exist_ok=True)

# save model
model.save("artifacts/news_classifier_ann_model.h5")

# tokenizer
with open("artifacts/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenzier, f)

# save the encoder
with open("artifacts/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)


























