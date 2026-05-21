from flask import Flask, request, jsonify, render_template
import joblib, json
import numpy as np
import pandas as pd

app = Flask(__name__)
model      = joblib.load('autism_model.pkl')
encoders   = joblib.load('encoders.pkl')
feature_cols = json.load(open('feature_columns.json'))

cat_cols = ['gender', 'ethnicity', 'jaundice', 'austim',
            'contry_of_res', 'used_app_before', 'relation']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    df = pd.DataFrame([data])

    # Encode categorical columns using saved encoders
    for col in cat_cols:
        le = encoders[col]
        # Handle unseen values gracefully
        df[col] = df[col].apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else 0
        )

    df = df[feature_cols]   # ensure correct column order

    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return jsonify({
        'prediction': int(pred),
        'probability': round(float(prob) * 100, 1),
        'result': 'Likely ASD' if pred == 1 else 'Unlikely ASD'
    })

if __name__ == '__main__':
    app.run(debug=True)