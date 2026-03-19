import os
import re
import joblib
import pandas as pd
from flask import Flask, render_template, request, flash, redirect

app = Flask(__name__)
app.secret_key = "super_secret_gender_key"

# Load models from parent directory
MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    vectorizer = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib'))
    rf_model = joblib.load(os.path.join(MODEL_DIR, 'rf_model.joblib'))
    print("Models loaded successfully.")
except Exception as e:
    vectorizer = None
    rf_model = None
    print(f"Error loading models: {e}")

def preprocess_name(name):
    if not isinstance(name, str): return ""
    name = name.lower().strip()
    if not name: return ""
    name = name.split()[0]
    name = re.sub(r'[^a-z]', '', name)
    return name

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if not vectorizer or not rf_model:
            flash("Error: Models are not loaded. Ensure rf_model.joblib exists.", "danger")
            return redirect(request.url)
            
        names_list = []
        
        # 1. Text input
        text_input = request.form.get('names_text', '')
        if text_input:
            names_list.extend([n.strip() for n in text_input.split(',') if n.strip()])
            
        # 2. File input
        if 'file' in request.files:
            file = request.files['file']
            if file.filename:
                ext = file.filename.split('.')[-1].lower()
                try:
                    if ext == 'txt':
                        content = file.read().decode('utf-8', errors='ignore')
                        # Handle both comma separated and newline separated
                        content = content.replace('\n', ',').replace('\r', ',')
                        names_list.extend([n.strip() for n in content.split(',') if n.strip()])
                    elif ext in ['xls', 'xlsx']:
                        df = pd.read_excel(file)
                        # Assume the first column contains the names
                        first_col = df.iloc[:, 0].dropna().astype(str).tolist()
                        names_list.extend([n.strip() for n in first_col if n.strip()])
                    else:
                        flash("Unsupported file format. Please upload .txt or .xlsx", "danger")
                        return redirect(request.url)
                except Exception as e:
                    flash(f"Error reading file: {e}", "danger")
                    return redirect(request.url)
        
        if not names_list:
            flash("Please enter names or upload a valid file.", "warning")
            return redirect(request.url)
            
        # Preprocess names
        processed_names = [preprocess_name(n) for n in names_list]
        valid_indices = [i for i, n in enumerate(processed_names) if n]
        
        if not valid_indices:
            flash("No valid alphabetical names found to predict.", "warning")
            return redirect(request.url)
            
        valid_processed = [processed_names[i] for i in valid_indices]
        valid_original = [names_list[i] for i in valid_indices]
        
        # Predict
        X_vec = vectorizer.transform(valid_processed)
        preds = rf_model.predict(X_vec)
        
        results = []
        male_count = 0
        female_count = 0
        
        for orig, pred in zip(valid_original, preds):
            gender_str = "Male" if pred == 1 else "Female"
            results.append({"name": orig, "gender": gender_str})
            if pred == 1:
                male_count += 1
            else:
                female_count += 1
                
        return render_template('result.html', results=results, male_count=male_count, female_count=female_count, total=len(results))
        
    return render_template('index.html')

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, port=5000)
