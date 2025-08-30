from flask import Flask, render_template, request
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

app = Flask(__name__)

# Load Linear Regression model
lr_model = joblib.load("linear_regression_model.pkl")

# Load LSTM model (fix lỗi mse)
lstm_model = load_model("lstm_model.h5",
                        custom_objects={"mse": tf.keras.metrics.MeanSquaredError()})

# Giả sử scaler đã dùng khi train là MinMaxScaler()
scaler = MinMaxScaler()

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        year = int(request.form['year'])  # người dùng nhập năm muốn dự đoán

        # 🔹 Linear Regression dự đoán
        lr_pred = lr_model.predict(np.array([[year]]))[0]

        # 🔹 LSTM dự đoán
        # Với LSTM, ta cần một chuỗi (12 bước thời gian). Ở đây demo nhập thủ công 12 giá trị.
        lstm_input = []
        for i in range(1, 13):
            lstm_input.append(float(request.form[f'month{i}']))

        # Chuẩn hóa input
        lstm_input = np.array(lstm_input).reshape(-1, 1)
        scaled_input = scaler.fit_transform(lstm_input)  # ⚠️ ở thực tế nên load scaler đã lưu
        scaled_input = scaled_input.reshape((1, 12, 1))

        lstm_pred = lstm_model.predict(scaled_input)
        lstm_pred = scaler.inverse_transform(lstm_pred)[0][0]

        return render_template("index.html",
                               prediction_text=f"Linear Regression ({year}): {lr_pred:.3f}°C | "
                                               f"LSTM: {lstm_pred:.3f}°C")

    except Exception as e:
        return render_template("index.html", prediction_text=f"Lỗi: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
