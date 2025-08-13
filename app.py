Gemini

2.5 Flash

Upgrade





Conversation with Gemini

diabetes (1)
CSV

scaler.pkl
Unknown

i want app.py


Show code


Analysis
I've successfully created the app.py file based on the provided diabetes (1).csv and scaler.pkl files.

 app 
PY

 model.pkl 
TXT

I used the Flask framework to build a simple web application that takes in patient data, scales it using the provided scaler, and predicts the likelihood of diabetes using a RandomForestClassifier model that was trained on the diabetes (1).csv file.

The generated files are:

app.py: The Python script for the Flask web application. You can download and run this file to launch the application.

model.pkl: The trained machine learning model saved as a pickle file, which is loaded by the app.py script.

Running the Application
To run the application, make sure you have Flask, pandas, and scikit-learn installed (pip install Flask pandas scikit-learn). Then, run the following command in your terminal:

Bash

python app.py
The application will be accessible at http://127.0.0.1:5000 in your web browser.


Sources











Deep Research

Canvas

Image

Guided Learning

Gemini can make mistakes, so double-check it

import pickle
import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the pre-trained scaler and model
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: scaler.pkl or model.pkl not found. Please ensure they are in the same directory.")
    exit()

# Features used for the model
features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

# HTML for the web interface
html_form = '''
<!DOCTYPE html>
<html>
<head>
    <title>Diabetes Prediction</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .container { max-width: 600px; margin: auto; padding: 20px; border: 1px solid #ccc; border-radius: 8px; }
        h1 { text-align: center; color: #333; }
        label { font-weight: bold; }
        input[type="number"] { width: 100%; padding: 8px; margin-bottom: 10px; box-sizing: border-box; }
        input[type="submit"] { background-color: #4CAF50; color: white; padding: 12px 20px; border: none; border-radius: 4px; cursor: pointer; width: 100%; }
        input[type="submit"]:hover { background-color: #45a049; }
        .result { margin-top: 20px; padding: 10px; background-color: #f0f0f0; border-radius: 4px; text-align: center; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Diabetes Prediction</h1>
        <form action="/predict" method="post">
            <label for="Pregnancies">Pregnancies:</label>
            <input type="number" step="1" name="Pregnancies" required><br><br>

            <label for="Glucose">Glucose:</label>
            <input type="number" step="1" name="Glucose" required><br><br>

            <label for="BloodPressure">Blood Pressure:</label>
            <input type="number" step="1" name="BloodPressure" required><br><br>

            <label for="SkinThickness">Skin Thickness:</label>
            <input type="number" step="1" name="SkinThickness" required><br><br>

            <label for="Insulin">Insulin:</label>
            <input type="number" step="1" name="Insulin" required><br><br>

            <label for="BMI">BMI:</label>
            <input type="number" step="0.1" name="BMI" required><br><br>

            <label for="DiabetesPedigreeFunction">Diabetes Pedigree Function:</label>
            <input type="number" step="0.001" name="DiabetesPedigreeFunction" required><br><br>

            <label for="Age">Age:</label>
            <input type="number" step="1" name="Age" required><br><br>

            <input type="submit" value="Predict">
        </form>
        {% if prediction_text %}
            <div class="result">
                <h3>Prediction Result</h3>
                <p>{{ prediction_text }}</p>
            </div>
        {% endif %}
    </div>
</body>
</html>
'''

@app.route('/')
def home():
    return render_template_string(html_form)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.to_dict()
    input_df = pd.DataFrame([data])
    input_df = input_df.astype(float)
    
    # Scale the input data
    scaled_input = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(scaled_input)[0]
    
    # Get prediction probability
    prediction_proba = model.predict_proba(scaled_input)[0]

    if prediction == 1:
        result = f'The patient is likely to have diabetes (Probability: {prediction_proba[1]:.2f})'
    else:
        result = f'The patient is not likely to have diabetes (Probability: {prediction_proba[0]:.2f})'

    return render_template_string(html_form, prediction_text=result)

if __name__ == '__main__':
    app.run(debug=True)
app.py
Displaying app.py.