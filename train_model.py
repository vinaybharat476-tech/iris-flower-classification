import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🌺 IRIS FLOWER CLASSIFICATION - MODEL TRAINING")
print("=" * 60)

# ============== LOAD DATASET ==============
print("\n📂 Loading Iris dataset...")

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name='species')

# Create mapping for species names
species_names = iris.target_names  # ['setosa', 'versicolor', 'virginica']
species_mapping = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}

print(f"\n✓ Dataset loaded: {len(X)} flowers, {len(iris.feature_names)} features")
print(f"✓ Classes: {', '.join(species_names)}")
print("\nFirst 5 flowers:")
print(X.head())
print("\nDataset statistics:")
print(X.describe())

# ============== DATA EXPLORATION ==============
print("\n📊 Class distribution:")
for i, name in enumerate(species_names):
    count = (y == i).sum()
    print(f"  {name.capitalize():15s}: {count:3d} flowers")

# ============== TRAIN TEST SPLIT ==============
print("\n🔀 Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Training set: {len(X_train)} flowers")
print(f"  Testing set: {len(X_test)} flowers")

# ============== FEATURE SCALING ==============
print("\n📊 Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============== TRAIN MODEL ==============
print("\n🚀 Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

# ============== EVALUATE ==============
print("\n✅ Model trained successfully!")

# Predictions
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n📈 ACCURACY: {accuracy:.2%}")

print("\n📊 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=species_names))

print("\n🔍 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# ============== FEATURE IMPORTANCE ==============
print("\n🎯 Feature Importance:")
feature_importance = pd.DataFrame({
    'Feature': iris.feature_names,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

for idx, row in feature_importance.iterrows():
    importance_bar = '█' * int(row['Importance'] * 50)
    print(f"  {row['Feature']:25s}: {importance_bar} {row['Importance']:.4f}")

# ============== SAVE MODEL ==============
print("\n💾 Saving model...")

# Save model
pickle.dump(model, open('iris_model.pkl', 'wb'))

# Save scaler
pickle.dump(scaler, open('iris_scaler.pkl', 'wb'))

# Save feature names
pickle.dump(iris.feature_names, open('iris_features.pkl', 'wb'))

# Save species mapping
pickle.dump(species_mapping, open('iris_species_mapping.pkl', 'wb'))

print("""
✅ ALL FILES SAVED SUCCESSFULLY!
✓ iris_model.pkl           (Trained model)
✓ iris_scaler.pkl          (Feature scaler)
✓ iris_features.pkl        (Feature names)
✓ iris_species_mapping.pkl (Species names)

🎉 Ready for web app deployment!
""")