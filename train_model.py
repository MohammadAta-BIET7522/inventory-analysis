import pandas as pd
from sklearn.model_selection import train_test_split
import pickle
import os
from xgboost import XGBRegressor

# ------------------ LOAD ------------------
df = pd.read_csv("data/inventory.csv")

# ------------------ CLEAN ------------------
df = df.dropna()

# ------------------ FEATURE ENGINEERING ------------------
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month

print("Columns:", df.columns)

# ------------------ FEATURES ------------------
X = df[['Price', 'Inventory Level', 'Month']]
y = df['Units Sold']

# ------------------ SPLIT ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------ MODEL ------------------
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------ SAVE ------------------
os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/model.pkl", "wb"))

print("✅ Model trained successfully!")