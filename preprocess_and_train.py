import pandas as pd
import numpy as np
import re
import os
import joblib
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def preprocess_name(name):
    if not isinstance(name, str):
        return ""
    # Lowercase
    name = name.lower()
    # If there are multiple words, take the first word as the first name (mainly for Travel details)
    name = name.split()[0]
    # Remove extra characters (keep only a-z)
    name = re.sub(r'[^a-z]', '', name)
    return name

def encode_gender(gender):
    if not isinstance(gender, str):
        return np.nan
    gender = gender.lower().strip()
    if gender.startswith('m'):
        return 1
    elif gender.startswith('f'):
        return 0
    else:
        return np.nan

def load_and_preprocess_data():
    print("Loading datasets...")
    
    # 1. Airline Dataset
    df_airline = pd.read_csv("Airline Dataset.csv")
    df_airline = df_airline[['First Name', 'Gender']].rename(columns={'First Name': 'name', 'Gender': 'gender'})
    
    # 2. Billionaires Dataset
    df_billionaires = pd.read_csv("Billionaires Statistics Dataset.csv")
    df_billionaires = df_billionaires[['firstName', 'gender']].rename(columns={'firstName': 'name'})
    
    # 3. Travel Dataset
    df_travel = pd.read_csv("Travel details dataset.csv")
    df_travel = df_travel[['Traveler name', 'Traveler gender']].rename(columns={'Traveler name': 'name', 'Traveler gender': 'gender'})
    
    print("Combining datasets...")
    df = pd.concat([df_airline, df_billionaires, df_travel], ignore_index=True)
    
    print(f"Total rows before preprocessing: {len(df)}")
    
    # Preprocess
    df['name'] = df['name'].apply(preprocess_name)
    df['gender'] = df['gender'].apply(encode_gender)
    
    # Drop rows with empty name or missing gender
    df.replace("", np.nan, inplace=True)
    df.dropna(subset=['name', 'gender'], inplace=True)
    
    # Convert gender to integer
    df['gender'] = df['gender'].astype(int)
    
    print(f"Total rows after preprocessing: {len(df)}")
    
    # Save to CSV
    output_file = "processed_names_gender.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved processed data to {output_file}")
    
    return df

def train_ml_model(X_train, X_test, y_train, y_test):
    print("\n--- Training Machine Learning Model (Random Forest) ---")
    
    # Feature extraction (character n-grams)
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 3), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_vec, y_train)
    
    # Evaluate
    preds = rf.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"ML Model Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, preds, target_names=['Female (0)', 'Male (1)']))
    
    print("Saving ML model and vectorizer...")
    joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')
    joblib.dump(rf, 'rf_model.joblib')
    
    return vectorizer, rf

def train_dl_model(X_train, X_test, y_train, y_test):
    print("\n--- Training Deep Learning Model (LSTM) ---")
    
    # Tokenization at character level
    tokenizer = Tokenizer(char_level=True)
    tokenizer.fit_on_texts(X_train)
    
    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    
    maxlen = 20 # Assuming max name length is around 20 chars
    X_train_pad = pad_sequences(X_train_seq, maxlen=maxlen, padding='post')
    X_test_pad = pad_sequences(X_test_seq, maxlen=maxlen, padding='post')
    
    vocab_size = len(tokenizer.word_index) + 1
    
    # Build Model
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=32, input_length=maxlen),
        LSTM(64, return_sequences=False),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Train
    print("Training started...")
    history = model.fit(X_train_pad, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=1)
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test_pad, y_test, verbose=0)
    print(f"DL Model Accuracy: {accuracy:.4f}")
    
    print("Saving DL model, tokenizer, and history...")
    model.save('dl_model.keras')
    with open('tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open('dl_history.pickle', 'wb') as handle:
        pickle.dump(history.history, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    return tokenizer, model

def main():
    df = load_and_preprocess_data()
    
    # Ensure balanced dataset or just proceed with what we have
    X = df['name'].values
    y = df['gender'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Saving test data for evaluation script...")
    np.save('X_test.npy', X_test)
    np.save('y_test.npy', y_test)
    
    # ML
    train_ml_model(X_train, X_test, y_train, y_test)
    
    # DL
    train_dl_model(X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    main()
