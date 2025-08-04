import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import csv

# ✅ Read the file in safe mode by ignoring quote characters
with open("DropOut.csv", "r", encoding="utf-8", errors="replace") as f:
    lines = f.readlines()

# Remove problematic quotes and BOM characters
lines = [line.replace('"', '').replace('\ufeff', '') for line in lines]

# Save to a clean version
with open("DropOut_clean.csv", "w", encoding="utf-8") as f:
    f.writelines(lines)

# ✅ Now read the cleaned CSV
df = pd.read_csv("DropOut_clean.csv", sep=';', engine='python')

# 🧹 Clean column names
df.columns = df.columns.str.strip().str.replace('\t', '').str.lower()

# ✅ Rename important columns
df.rename(columns={
    'course': 'department',
    'target': 'status'
}, inplace=True)

# 🔁 Map readable status labels
df['status'] = df['status'].map({
    'Dropout': 'dropped',
    'Graduate': 'graduated',
    'Enrolled': 'active'
})

# 📊 Dropout Summary
dropout_summary = df.groupby('department')['status'].value_counts().unstack().fillna(0)
dropout_summary['total'] = dropout_summary.sum(axis=1)
if 'dropped' not in dropout_summary.columns:
    dropout_summary['dropped'] = 0
dropout_summary['dropout_rate'] = (dropout_summary['dropped'] / dropout_summary['total']) * 100

# 📈 Plot
plt.figure(figsize=(10, 6))
sns.barplot(x=dropout_summary.index.astype(str), y=dropout_summary['dropout_rate'])
plt.title("Dropout Rate by Department")
plt.ylabel("Dropout Rate (%)")
plt.xlabel("Department (Course Code)")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# 💾 Save final result
df = df.merge(dropout_summary[['dropout_rate']], on='department')
df.to_csv("dropout_rate_analysis.csv", index=False)
print("✅ File saved: dropout_rate_analysis.csv")
