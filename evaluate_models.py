
import os
import numpy as np
import joblib
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

def plot_dl_history(history):
    print("Plotting DL Training History...")
    epochs = range(1, len(history['accuracy']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['accuracy'], label='Train Accuracy', marker='o')
    plt.plot(epochs, history['val_accuracy'], label='Validation Accuracy', marker='o')
    plt.title('DL Model Accuracy vs Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['loss'], label='Train Loss', marker='o')
    plt.plot(epochs, history['val_loss'], label='Validation Loss', marker='o')
    plt.title('DL Model Loss vs Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('dl_training_history.png')
    print("Saved -> dl_training_history.png")
    plt.close()

def plot_confusion_matrix(y_true, y_pred, model_name, filename):
    print(f"Plotting Confusion Matrix for {model_name}...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Female (0)', 'Male (1)'], 
                yticklabels=['Female (0)', 'Male (1)'])
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Saved -> {filename}")
    plt.close()

def plot_roc_curve(y_true, rf_probs, dl_probs):
    print("Plotting Combined ROC Curve...")
    rf_fpr, rf_tpr, _ = roc_curve(y_true, rf_probs)
    rf_auc = auc(rf_fpr, rf_tpr)
    
    dl_fpr, dl_tpr, _ = roc_curve(y_true, dl_probs)
    dl_auc = auc(dl_fpr, dl_tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(rf_fpr, rf_tpr, label=f'Random Forest (AUC = {rf_auc:.4f})')
    plt.plot(dl_fpr, dl_tpr, label=f'Deep Learning (LSTM) (AUC = {dl_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.grid(True)
    
    plt.savefig('roc_curve_combined.png')
    print("Saved -> roc_curve_combined.png")
    plt.close()

def main():
    print("\n--- Starting Model Evaluation Script ---")
    
    # Load Test Data
    print("Loading test data...")
    X_test = np.load('X_test.npy', allow_pickle=True)
    y_test = np.load('y_test.npy', allow_pickle=True)
    
    # Load ML Model
    print("Loading ML models (Random Forest + TF-IDF)...")
    rf_model = joblib.load('rf_model.joblib')
    vectorizer = joblib.load('tfidf_vectorizer.joblib')
    
    # Load DL Model
    print("Loading DL models (LSTM + Tokenizer + History)...")
    dl_model = load_model('dl_model.keras')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    with open('dl_history.pickle', 'rb') as handle:
        history = pickle.load(handle)
        
    print(f"\nLoaded {len(X_test)} test sample(s). Evaluating models...")
    
    # 1. Plot History
    plot_dl_history(history)
    
    # 2. Predict with RF
    X_test_vec = vectorizer.transform(X_test)
    rf_preds_class = rf_model.predict(X_test_vec)
    rf_probs = rf_model.predict_proba(X_test_vec)[:, 1]
    
    # 3. Predict with DL
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    X_test_pad = pad_sequences(X_test_seq, maxlen=20, padding='post')
    dl_probs = dl_model.predict(X_test_pad, verbose=0).ravel()
    dl_preds_class = (dl_probs > 0.5).astype(int)
    
    # 4. Accuracy Prints
    rf_acc = accuracy_score(y_test, rf_preds_class)
    dl_acc = accuracy_score(y_test, dl_preds_class)
    print(f"\n[Validation Set Accuracy]")
    print(f"Random Forest: {rf_acc:.4f}")
    print(f"Deep Learning: {dl_acc:.4f}\n")
    
    # 5. Plot Confusion Matrices
    plot_confusion_matrix(y_test, rf_preds_class, "Random Forest", "rf_confusion_matrix.png")
    plot_confusion_matrix(y_test, dl_preds_class, "Deep Learning (LSTM)", "dl_confusion_matrix.png")
    
    # 6. Plot ROC Curves
    plot_roc_curve(y_test, rf_probs, dl_probs)
    
    print("\nEvaluation successfully completed! All metric plots have been saved.")

if __name__ == "__main__":
    main()
