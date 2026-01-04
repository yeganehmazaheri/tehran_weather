import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

df = pd.read_csv(r"C:\Users\yeganeh\Desktop\tehran.py\open-meteo-35.69N51.44E1183m (8).csv")

# ساخت ستون "Day"
df["Day"] = np.arange(len(df))

# ساخت ستون "Tomorrowد
df["Tomorrow"] = df["temperature"].shift(-1)

# حذف مقادیر NaN
df.dropna(inplace=True)

# ویژگی‌های
X = df[["Day", "temperature"]].values
y = df["Tomorrow"].values

# تقسیم داده‌ها
x_train, x_test, y_train, y_test = train_test_split(X, y, train_size=0.8, shuffle=False)

# ساخت مدل
model = LinearRegression()
model.fit(x_train, y_train)

# پیش‌بینی
y_pred_train = model.predict(x_train)
y_pred_test = model.predict(x_test)

# محاسبه RMSE
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
print("RMSE Train:", rmse_train)
print("RMSE Test:", rmse_test)

# رسم نمودار با محور Day
plt.figure(figsize=(14,6))
plt.plot(x_train[:,0], y_train, 'g', label="Actual Train")
plt.plot(x_train[:,0], y_pred_train, 'r--', label="Predicted Train")
plt.plot(x_test[:,0], y_test, 'b', label="Actual Test")
plt.plot(x_test[:,0], y_pred_test, 'm', label="Predicted Test")
plt.legend()
plt.title("Temperature Prediction (Next Hour)")
plt.xlabel("Day Index")
plt.ylabel("Temperature")
plt.grid(True)
plt.show()
