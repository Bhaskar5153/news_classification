from fastapi import FastAPI
import numpy as np
import pickle
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from pydantic import BaseModel

# laod the model

model = load_model(r'C:\Users\Priya Bhaskar\OneDrive\Documents\project_4_news_classification\news_classification\artifacts\news_classifier_ann_model.h5')
tokenizer = pickle.load(open(r"C:\Users\Priya Bhaskar\OneDrive\Documents\project_4_news_classification\news_classification\artifacts\tokenizer.pkl", mode='rb'))
label_encoder = pickle.load(open(r"C:\Users\Priya Bhaskar\OneDrive\Documents\project_4_news_classification\news_classification\artifacts\label_encoder.pkl", mode='rb'))


app = FastAPI()

class TextInput(BaseModel):
    text: str

@app.post("/predict")
def predict_subject(input: TextInput):
    seq = tokenizer.texts_to_sequences([input.text])
    pad = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=300)
    pred = model.predict(pad)
    predicted_class = label_encoder.classes_[np.argmax(pred)]
    return {"Predicted Subject: ", predicted_class}