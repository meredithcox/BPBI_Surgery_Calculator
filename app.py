from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
model = joblib.load('random_forest_model.joblib') # Load your trained model

try:
    imputer = joblib.load("imputer.joblib")
except:
    imputer = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    input_data = request.form.to_dict()

    X_input = pd.DataFrame([input_data])

    X_input = X_input.replace(r'^\s*$', np.nan, regex=True)

    for col in X_input.columns:
        try:
            X_input[col] = X_input[col].astype(float)
        except ValueError:
            pass

    if imputer:
        try:
            X_input = pd.DataFrame(imputer.transform(X_input), columns=X_input.columns)
        except Exception as e:
            print(f"Imputation warning: {e}")

    X_input = X_input.reindex(columns=model.feature_names_in_, fill_value=0)

    X_input = X_input.fillna(0)

    if 'DIAG_AGE' in X_input.columns:
        X_input['DIAG_AGE'] = X_input['DIAG_AGE'] / 12

    
    try:
        pred = model.predict(X_input)[0]
        prob = (
            model.predict_proba(X_input)[0][1]
            if hasattr(model, 'predict_proba')
            else None
        )
        prob = prob * 100
        
    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error during prediction: {e}"
        )

    
    result_text = ""
    if prob is not None:
        result_text += f" Probability of requiring nerve reconstruction: {prob:.2f}%"

    return render_template('index.html', prediction_text=result_text)

if __name__ == '__main__':
    app.run(debug=True)
