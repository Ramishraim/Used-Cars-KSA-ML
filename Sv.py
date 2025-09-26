import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder

# === 1. Load Dataset ===
file_path = r'C:\Users\ramis\OneDrive\Desktop\Datasets\UsedCars_KSA.csv'
target_column = 'Price'

df = pd.read_csv(file_path)

# === 2. Drop rows with missing target ===
df = df.dropna(subset=[target_column])

# === 3. Separate features and label ===
X = df.drop(target_column, axis=1)
y = df[target_column]

# === 4. Handle non-numeric labels in y (if needed) ===
if y.dtype == 'object':
    y = LabelEncoder().fit_transform(y)

# === 5. One-hot encode categorical features ===
X = pd.get_dummies(X)

# === 6. Feature Scaling ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === 7. Train-Test Split ===
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# === 8. Train SVM and Measure Time ===
start_time = time.time()

clf = LinearSVC(max_iter=10000)
clf.fit(X_train, y_train)

end_time = time.time()

# === 9. Predict & Evaluate ===
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

# === 10. Print Results ===
print(f"\n⏱️ Training Time: {end_time - start_time:.2f} seconds")
print(f"✅ Accuracy:  {accuracy:.4f}")
print(f"✅ Precision: {precision:.4f}")
print(f"✅ Recall:    {recall:.4f}")
print(f"✅ F1 Score:  {f1:.4f}")
