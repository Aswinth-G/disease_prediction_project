import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
import pickle
import os

print(" Starting training...")

# --- 1. Setup and Load Data ---
# Ensure the 'models' directory exists
os.makedirs('models', exist_ok=True) 

# Load dataset
if not os.path.exists("diabetes.csv"):
    print(" ERROR: diabetes.csv not found! Please check the file path.")
    exit()

try:
    data = pd.read_csv("diabetes.csv")
    print(" Dataset loaded, shape:", data.shape)
except Exception as e:
    print(f" ERROR: Failed to read diabetes.csv. Details: {e}")
    exit()

# === CRITICAL DATA CLEANING STEP ===
# Drop rows where the 'Outcome' (target variable y) is missing (NaN)
initial_rows = data.shape[0]
data.dropna(subset=['Outcome'], inplace=True)
cleaned_rows = data.shape[0]

if initial_rows != cleaned_rows:
    print(f" Cleaned data: Removed {initial_rows - cleaned_rows} row(s) with missing 'Outcome'.")

print(" Dataset loaded, shape:", data.shape)


X = data.drop("Outcome", axis=1) # Features (all 8 columns)
y = data["Outcome"] # Target

# ---- 2. Decision Tree (Classification) ----
print("Training Decision Tree...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
pickle.dump(dt, open("models/decision_tree.pkl", "wb"))
print(" Decision Tree saved to models/decision_tree.pkl")

# ---- 3. Linear Regression (Predicts Glucose based on BMI and Age) ----
print("Training Linear Regression...")
# Use features [BMI, Age] to predict target [Glucose]
# Note: For real-world use, you should ensure Glucose isn't zero/null for training
reg = LinearRegression()
reg.fit(X[["BMI", "Age"]], X["Glucose"]) 
pickle.dump(reg, open("models/regression.pkl", "wb"))
print(" Regression saved to models/regression.pkl")

# ---- 4. KMeans (Clustering using all 8 features) ----
print("Training KMeans Clustering...")
# Note: This uses ALL 8 features (X), which matches your required app.py correction.
kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
kmeans.fit(X)
pickle.dump(kmeans, open("models/kmeans.pkl", "wb"))
print(" KMeans saved to models/kmeans.pkl")

print("\n All models trained & saved successfully! You can now run python app.py")