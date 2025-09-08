from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model and preprocessing objects
model = joblib.load('/Users/boazm/OneDrive/Desktop/boaz project/effort_estimator/models/best_model_lr.pkl')
scaler = joblib.load('/Users/boazm/OneDrive/Desktop/boaz project/effort_estimator/models/scaler.pkl')
imputer = joblib.load('/Users/boazm/OneDrive/Desktop/boaz project/effort_estimator/models/imputer.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = {
            'Object points': float(request.form['object_points']),
            'Contract maturity': float(request.form['contract_maturity']),
            'Top management support': float(request.form['management_support']),
            'Project manager experience': float(request.form['manager_experience']),
            'Schedule quality': float(request.form['schedule_quality']),
            'Requirement accuracy level': float(request.form['requirement_accuracy'])
        }
        
        # Prepare features in correct order
        features = np.array([
            data['Object points'],
            data['Contract maturity'],
            data['Top management support'],
            data['Project manager experience'],
            data['Schedule quality'],
            data['Requirement accuracy level']
        ]).reshape(1, -1)
        
        # Preprocess
        features_imputed = imputer.transform(features)
        features_scaled = scaler.transform(features_imputed)
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'message': 'Effort estimation calculated successfully'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

if __name__ == '__main__':
    app.run(debug=True,port='5050')