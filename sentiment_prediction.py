import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# 📥 Load the data
df = pd.read_csv("dl_dataset.csv")

# 🧹 Clean column names
df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('-', '_').str.lower()

# 🎯 Define target and features
target_col = 'course_outcome___good_or_bad'
feature_cols = df.columns.difference(['name', target_col])

# Encode target: Good → 1, Bad → 0
df[target_col] = df[target_col].map({'Good': 1, 'Bad': 0})

# 💡 Check for missing values
df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())

# 📊 Feature matrix and target
X = df[feature_cols]
y = df[target_col]

# 🔀 Train-Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🧠 Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 🧪 Predict and evaluate
y_pred = model.predict(X_test)
print("✅ Classification Report:\n", classification_report(y_test, y_pred))
print("🎯 Accuracy Score:", accuracy_score(y_test, y_pred))

# 📈 Feature Importance
importances = model.feature_importances_
feature_importance = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

# Plot feature importance
plt.figure(figsize=(10,6))
sns.barplot(x=feature_importance.values, y=feature_importance.index)
plt.title("Feature Importance in Predicting Course Outcome")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# 📝 Add predictions to DataFrame
df['predicted_outcome'] = model.predict(X)

# 💾 Save for Power BI
df.to_csv("course_feedback_outcome_analysis.csv", index=False)
print("📁 Saved: course_feedback_outcome_analysis.csv")
