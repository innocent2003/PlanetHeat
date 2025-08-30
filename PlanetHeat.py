# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import joblib
# from sklearn.linear_model import LinearRegression
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# from scipy.stats import pearsonr
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout
#
# class TemperatureAnalysis:
#     def __init__(self):
#         self.df = None
#         self.yearly_data = None
#         self.scaler = MinMaxScaler()
#         self.lstm_model = None
#         self.lr_model = None
#         self.sequence_length = 12
#
#     def process_data(self):
#         """Tải và tiền xử lý dữ liệu"""
#         filepath = 'GlobalLandTemperaturesByCity.csv'
#         print(f"Đang tải dữ liệu từ {filepath} ...")
#
#         temperatures = pd.read_csv(filepath)
#         temperatures['dt'] = pd.to_datetime(temperatures['dt'])
#
#         # Xử lý null: loại bỏ dòng thiếu nhiệt độ
#         temperatures = temperatures.dropna(subset=['AverageTemperature'])
#
#         # Tính trung bình toàn cầu theo ngày
#         daily_mean = temperatures.groupby('dt')['AverageTemperature'].mean()
#
#         # Tính trung bình độ bất định theo ngày (có thể vẫn còn NaN)
#         daily_uncertainty = (
#             temperatures.groupby('dt')['AverageTemperatureUncertainty'].mean()
#         )
#
#         # Tạo dữ liệu năm
#         self.df = pd.DataFrame({
#             "AverageTemperature": daily_mean.resample('Y').mean(),
#             "AverageTemperatureUncertainty": daily_uncertainty.resample('Y').mean()
#         })
#
#         # Xử lý NaN còn sót lại bằng nội suy hoặc điền trung bình
#         self.df = self.df.interpolate(method='linear')  # nội suy tuyến tính
#         self.df = self.df.fillna(self.df.mean())        # nếu còn thì điền mean
#
#         self.yearly_data = self.df['AverageTemperature']
#
#         print(f"Dữ liệu đã tải xong, phạm vi thời gian: {self.df.index.min().year} - {self.df.index.max().year}")
#         return self.df
#
#
#     def train_linear_regression(self, start_year=None):
#         """Huấn luyện mô hình hồi quy tuyến tính"""
#         if start_year:
#             data = self.df[self.df.index.year >= start_year]
#         else:
#             data = self.df
#
#         corr, _ = pearsonr(data.index.year, data['AverageTemperature'])
#         print(f'Pearson correlation giữa Năm và Nhiệt độ TB: {corr:.4f}')
#
#         lr = LinearRegression()
#         X = data.index.year.values.reshape(-1,1)
#         y = data['AverageTemperature']
#         lr.fit(X, y)
#         y_pred = lr.predict(X)
#
#         plt.figure(figsize=(12,6))
#         plt.scatter(X, y, alpha=0.6)
#         plt.plot(X, y_pred, color="orange")
#         plt.xlabel('Year')
#         plt.ylabel('Temperature (°C)')
#         plt.title(f'Linear Regression ({start_year or data.index.min().year}-{data.index.max().year})')
#         plt.show()
#         plt.clf()
#
#         print(f"\nMức thay đổi nhiệt độ mỗi năm: {lr.coef_[0]:.4f}°C")
#         print(f"Mức thay đổi nhiệt độ mỗi thập kỷ: {lr.coef_[0] * 10:.4f}°C")
#
#         future_temps = lr.predict(np.array([2030, 2050]).reshape(-1,1))
#         print(f"\nNhiệt độ dự đoán:")
#         print(f"2030: {future_temps[0]:.3f}°C")
#         print(f"2050: {future_temps[1]:.3f}°C")
#
#         self.lr_model = lr
#         # ✅ Lưu model Linear Regression
#         joblib.dump(lr, "linear_regression_model.pkl")
#         print("✅ Linear Regression model đã lưu tại linear_regression_model.pkl")
#         return lr
#
#     def create_sequences(self, data):
#         X = []
#         for i in range(len(data) - self.sequence_length):
#             X.append(data[i:(i + self.sequence_length)])
#         return np.array(X)
#
#     def train_lstm(self, lookback=12):
#         data = self.df['AverageTemperature'].values.reshape(-1, 1)
#         scaled_data = self.scaler.fit_transform(data)
#
#         X, y = [], []
#         for i in range(len(scaled_data) - lookback):
#             X.append(scaled_data[i:(i + lookback)])
#             y.append(scaled_data[i + lookback])
#         X, y = np.array(X), np.array(y)
#
#         train_size = int(len(X) * 0.8)
#         X_train, y_train = X[:train_size], y[:train_size]
#         X_test, y_test = X[train_size:], y[train_size:]
#
#         model = Sequential([
#             LSTM(50, activation='relu', input_shape=(lookback, 1), return_sequences=True),
#             Dropout(0.2),
#             LSTM(50, activation='relu'),
#             Dropout(0.2),
#             Dense(1)
#         ])
#         model.compile(optimizer='adam', loss='mse')
#         history = model.fit(
#             X_train, y_train,
#             epochs=50,
#             batch_size=32,
#             validation_split=0.1,
#             verbose=1
#         )
#
#         self.lstm_model = model
#         # ✅ Lưu model LSTM
#         model.save("lstm_model.h5")
#         print("✅ LSTM model đã lưu tại lstm_model.h5")
#         return model, history
#
#     def evaluate_models(self):
#         metrics = {}
#         actual = self.df['AverageTemperature'].values
#
#         if self.lr_model is not None:
#             lr_pred = self.lr_model.predict(self.df.index.year.values.reshape(-1,1))
#             metrics['Linear Regression'] = {
#                 'MSE': mean_squared_error(actual, lr_pred),
#                 'RMSE': np.sqrt(mean_squared_error(actual, lr_pred)),
#                 'MAE': mean_absolute_error(actual, lr_pred),
#                 'R2': r2_score(actual, lr_pred),
#                 'MAPE': np.mean(np.abs((actual - lr_pred) / actual)) * 100
#             }
#
#         if self.lstm_model is not None:
#             X = self.create_sequences(self.scaler.transform(actual.reshape(-1,1)))
#             lstm_pred = self.lstm_model.predict(X)
#             lstm_pred = self.scaler.inverse_transform(lstm_pred)
#             actual_lstm = actual[self.sequence_length:]
#             metrics['LSTM'] = {
#                 'MSE': mean_squared_error(actual_lstm, lstm_pred),
#                 'RMSE': np.sqrt(mean_squared_error(actual_lstm, lstm_pred)),
#                 'MAE': mean_absolute_error(actual_lstm, lstm_pred),
#                 'R2': r2_score(actual_lstm, lstm_pred),
#                 'MAPE': np.mean(np.abs((actual_lstm - lstm_pred.flatten()) / actual_lstm)) * 100
#             }
#
#         for model_name, model_metrics in metrics.items():
#             print(f"\nKết quả đánh giá mô hình {model_name}:")
#             for metric_name, value in model_metrics.items():
#                 print(f"{metric_name}: {value:.4f}")
#
#         return metrics
#
# # =============================
# # Chạy thử
# print("Khởi tạo bộ phân tích...")
# analyzer = TemperatureAnalysis()
#
# print("\nTải và xử lý dữ liệu...")
# df = analyzer.process_data()
#
# print("\nHuấn luyện mô hình Hồi quy tuyến tính...")
# analyzer.train_linear_regression()
#
# print("\nHuấn luyện mô hình LSTM...")
# analyzer.train_lstm()
#
# print("\nĐánh giá hiệu năng mô hình...")
# metrics = analyzer.evaluate_models()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

class TemperatureAnalysis:
    def __init__(self):
        self.df = None
        self.yearly_data = None
        self.scaler = MinMaxScaler()
        self.lstm_model = None
        self.lr_model = None
        self.sequence_length = 12

    def process_data(self):
        """Tải và tiền xử lý dữ liệu"""
        filepath = 'GlobalLandTemperaturesByCity.csv'
        print(f"Đang tải dữ liệu từ {filepath} ...")

        temperatures = pd.read_csv(filepath)
        temperatures['dt'] = pd.to_datetime(temperatures['dt'])

        # Xử lý null: loại bỏ dòng thiếu nhiệt độ
        temperatures = temperatures.dropna(subset=['AverageTemperature'])

        # Tính trung bình toàn cầu theo ngày
        daily_mean = temperatures.groupby('dt')['AverageTemperature'].mean()

        # Tính trung bình độ bất định theo ngày (có thể vẫn còn NaN)
        daily_uncertainty = (
            temperatures.groupby('dt')['AverageTemperatureUncertainty'].mean()
        )

        # Tạo dữ liệu năm
        self.df = pd.DataFrame({
            "AverageTemperature": daily_mean.resample('Y').mean(),
            "AverageTemperatureUncertainty": daily_uncertainty.resample('Y').mean()
        })

        # Xử lý NaN còn sót lại bằng nội suy hoặc điền trung bình
        self.df = self.df.interpolate(method='linear')  # nội suy tuyến tính
        self.df = self.df.fillna(self.df.mean())        # nếu còn thì điền mean

        self.yearly_data = self.df['AverageTemperature']

        print(f"Dữ liệu đã tải xong, phạm vi thời gian: {self.df.index.min().year} - {self.df.index.max().year}")
        return self.df


    def train_linear_regression(self, start_year=None):
        """Huấn luyện mô hình hồi quy tuyến tính"""
        if start_year:
            data = self.df[self.df.index.year >= start_year]
        else:
            data = self.df

        corr, _ = pearsonr(data.index.year, data['AverageTemperature'])
        print(f'Pearson correlation giữa Năm và Nhiệt độ TB: {corr:.4f}')

        lr = LinearRegression()
        X = data.index.year.values.reshape(-1,1)
        y = data['AverageTemperature']
        lr.fit(X, y)
        y_pred = lr.predict(X)

        plt.figure(figsize=(12,6))
        plt.scatter(X, y, alpha=0.6)
        plt.plot(X, y_pred, color="orange")
        plt.xlabel('Year')
        plt.ylabel('Temperature (°C)')
        plt.title(f'Linear Regression ({start_year or data.index.min().year}-{data.index.max().year})')
        plt.show()
        plt.clf()

        print(f"\nMức thay đổi nhiệt độ mỗi năm: {lr.coef_[0]:.4f}°C")
        print(f"Mức thay đổi nhiệt độ mỗi thập kỷ: {lr.coef_[0] * 10:.4f}°C")

        future_temps = lr.predict(np.array([2030, 2050]).reshape(-1,1))
        print(f"\nNhiệt độ dự đoán:")
        print(f"2030: {future_temps[0]:.3f}°C")
        print(f"2050: {future_temps[1]:.3f}°C")

        self.lr_model = lr
        # ✅ Lưu model Linear Regression
        joblib.dump(lr, "linear_regression_model.pkl")
        print("✅ Linear Regression model đã lưu tại linear_regression_model.pkl")
        return lr

    def create_sequences(self, data):
        X = []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length)])
        return np.array(X)

    def train_lstm(self, lookback=12):
        data = self.df['AverageTemperature'].values.reshape(-1, 1)
        scaled_data = self.scaler.fit_transform(data)

        X, y = [], []
        for i in range(len(scaled_data) - lookback):
            X.append(scaled_data[i:(i + lookback)])
            y.append(scaled_data[i + lookback])
        X, y = np.array(X), np.array(y)

        train_size = int(len(X) * 0.8)
        X_train, y_train = X[:train_size], y[:train_size]
        X_test, y_test = X[train_size:], y[train_size:]

        model = Sequential([
            LSTM(50, activation='relu', input_shape=(lookback, 1), return_sequences=True),
            Dropout(0.2),
            LSTM(50, activation='relu'),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        history = model.fit(
            X_train, y_train,
            epochs=50,
            batch_size=32,
            validation_split=0.1,
            verbose=1
        )

        self.lstm_model = model
        # ✅ Lưu model LSTM
        model.save("lstm_model.h5")
        print("✅ LSTM model đã lưu tại lstm_model.h5")
        return model, history

    def evaluate_models(self):
        metrics = {}
        actual = self.df['AverageTemperature'].values

        if self.lr_model is not None:
            lr_pred = self.lr_model.predict(self.df.index.year.values.reshape(-1,1))
            metrics['Linear Regression'] = {
                'MSE': mean_squared_error(actual, lr_pred),
                'RMSE': np.sqrt(mean_squared_error(actual, lr_pred)),
                'MAE': mean_absolute_error(actual, lr_pred),
                'R2': r2_score(actual, lr_pred),
                'MAPE': np.mean(np.abs((actual - lr_pred) / actual)) * 100
            }

        if self.lstm_model is not None:
            X = self.create_sequences(self.scaler.transform(actual.reshape(-1,1)))
            lstm_pred = self.lstm_model.predict(X)
            lstm_pred = self.scaler.inverse_transform(lstm_pred)
            actual_lstm = actual[self.sequence_length:]
            metrics['LSTM'] = {
                'MSE': mean_squared_error(actual_lstm, lstm_pred),
                'RMSE': np.sqrt(mean_squared_error(actual_lstm, lstm_pred)),
                'MAE': mean_absolute_error(actual_lstm, lstm_pred),
                'R2': r2_score(actual_lstm, lstm_pred),
                'MAPE': np.mean(np.abs((actual_lstm - lstm_pred.flatten()) / actual_lstm)) * 100
            }

        for model_name, model_metrics in metrics.items():
            print(f"\nKết quả đánh giá mô hình {model_name}:")
            for metric_name, value in model_metrics.items():
                print(f"{metric_name}: {value:.4f}")

        return metrics

# =============================
# Chạy thử
print("Khởi tạo bộ phân tích...")
analyzer = TemperatureAnalysis()

print("\nTải và xử lý dữ liệu...")
df = analyzer.process_data()

print("\nHuấn luyện mô hình Hồi quy tuyến tính...")
analyzer.train_linear_regression()

print("\nHuấn luyện mô hình LSTM...")
analyzer.train_lstm()

print("\nĐánh giá hiệu năng mô hình...")
metrics = analyzer.evaluate_models()
