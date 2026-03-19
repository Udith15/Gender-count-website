# Gender Prediction based on Name - Implementation Plan

## Goal Description
The goal is to combine three datasets (`Airline Dataset.csv`, `Billionaires Statistics Dataset.csv`, `Travel details dataset.csv`), extract the name and gender columns, preprocess the text, and train both a Machine Learning (Random Forest) and a Deep Learning model to predict gender from a given name.

## Proposed Changes

### Data Preprocessing & CSV Generation
- **Extract Data**:
  - From `Airline Dataset.csv`: Extract `First Name` and `Gender`.
  - From `Billionaires Statistics Dataset.csv`: Extract `firstName` and `gender`.
  - From `Travel details dataset.csv`: Extract `Traveler name` (first name portion ideally) and `Traveler gender`.
- **Preprocess**:
  - Lowercase all names.
  - Remove any extra characters (non-alphabetical) using regular expressions.
  - Standardize gender labels and encode them: `male`/`m` -> `1`, `female`/`f` -> `0`.
  - Drop incomplete rows.
- **Save**: Write the combined and cleaned data to a new CSV file named `processed_names_gender.csv`.

### Model Building Script
I will create a Python script (e.g., `main.py`) that performs the following:
1. **Machine Learning Model**:
   - Feature engineering: Extract character-level n-grams using `TfidfVectorizer` (since names rely on character patterns rather than words).
   - Model: Train a `RandomForestClassifier`.
   - Evaluation: Output accuracy and a classification report.
2. **Deep Learning Model**:
   - Feature engineering: Character-level tokenization and padding.
   - Model: Build a Sequential neural network (e.g., Embedding layer + LSTM/GRU or Dense layers) using TensorFlow/Keras.
   - Train the model and output its evaluation metrics.

### Environment Setup
- Activate the newly created `gendercount` environment.
- Install necessary dependencies: `pandas`, `scikit-learn`, `tensorflow`, `nltk` (if needed).

## Verification Plan
### Automated Tests
- Run the python script to ensure it executes without errors, generates the output CSV `processed_names_gender.csv`, and prints the evaluation metrics for both models.
- Verify the saved CSV has exactly 2 columns (`name` and `gender`) and the values are properly formatted.

### Manual Verification
- Inspect the output metrics on the terminal.
- Review the `processed_names_gender.csv` file's first few lines to ensure data looks clean.
