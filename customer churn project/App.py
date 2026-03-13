from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    print(f"Error loading model: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('index.html')

    try:
        # 1. Model ke expected features ki list lein
        feature_names = list(model.feature_names_in_)

        # 2. Form se data nikalte waqt error checking karein
        input_data = []
        for feature in feature_names:
            # Agar HTML form mein name match nahi hoga, to ye error message dega
            value = request.form.get(feature)
            if value is None:
                return render_template('index.html', 
                    prediction_text=f"Error: HTML form field name '{feature}' match nahi kar raha!")
            input_data.append(float(value))

        # 3. DataFrame banayein
        input_df = pd.DataFrame([input_data], columns=feature_names)

        # 4. Prediction
        prediction = model.predict(input_df)[0]
        result = "Customer Will Churn ❌" if prediction == 1 else "Customer Will Not Churn ✅"

        return render_template('index.html', prediction_text=result)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)