import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# === Load and preprocess dataset ===
path = r'C:\Users\ramis\OneDrive\Desktop\Datasets\UsedCars_KSA.csv'
df = pd.read_csv(path)

# Drop rows with missing target values (optional if target exists)
target_column = 'Price'
if target_column not in df.columns:
    raise ValueError(f"Target column '{target_column}' not found in dataset.")

df = df.dropna(subset=[target_column])

# Handle categorical variables
for col in df.select_dtypes(include=['object']).columns:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# Separate features and target
X = df.drop(columns=[target_column])
y = df[target_column]

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === KNN Regression ===
start_time = time.time()

knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

end_time = time.time()
elapsed_time = end_time - start_time

# === Evaluation Metrics ===
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))  # Manual RMSE
r2 = r2_score(y_test, y_pred)

print(f"\n--- KNN Regression Results ---")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")
print(f"Elapsed Time: {elapsed_time:.2f} seconds")
