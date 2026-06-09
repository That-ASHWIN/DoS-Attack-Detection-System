import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

print("Loading dataset...")

# Dataset load
df = pd.read_csv("cicids2017_cleaned.csv")

print("Dataset loaded!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Features
X = df.drop("Attack Type", axis=1)

# Target
y = df["Attack Type"]

# Convert labels to numbers
encoder = LabelEncoder()
y = encoder.fit_transform(y)

print("Splitting dataset...")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training started...")

# Faster Random Forest
model = RandomForestClassifier(
    n_estimators=20,
    random_state=42,
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

print("Training completed!")

# Predict
pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, pred)

print("\n====================")
print("Accuracy =", accuracy)
print("====================\n")

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(encoder, "encoder.pkl")

print("Model Saved Successfully!")
print("encoder.pkl Saved Successfully!")python3 train.py