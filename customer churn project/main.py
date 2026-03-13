import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# Load Dataset

df = pd.read_excel("Telco_customer_churn.xlsx")
df = df.dropna()

# Encode categorical columns

categorical_cols = df.select_dtypes(include=['object']).columns
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Define Features & Target

X = df.drop(['Churn Value', 'CustomerID', 'Churn Label', 'Churn Reason'], axis=1)
y = df['Churn Value']

# Split Data

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test Model

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Random Forest Classifier Accuracy:", accuracy)

# Feature Importance

importances = model.feature_importances_
features = X.columns
indices = importances.argsort()[::-1]

# Enhanced Plot using Seaborn

plt.figure(figsize=(12,8))
sns.barplot(x=importances[indices], y=features[indices], palette="viridis")
plt.title("Feature Importance - Random Forest", fontsize=16)
plt.xlabel("Importance", fontsize=14)
plt.ylabel("Features", fontsize=14)
plt.tight_layout()
plt.show()

# Save the model

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)