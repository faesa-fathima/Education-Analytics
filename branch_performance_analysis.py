import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Placement_Data_Full_Class.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace(" ", "_")

# Drop missing salary for those not placed
df['salary'] = pd.to_numeric(df['salary'], errors='coerce')
df['status'] = df['status'].map({'Placed': 1, 'Not Placed': 0})

# Print placement summary
print("\n📊 Placement Summary:")
print(df['status'].value_counts(normalize=True) * 100)

# Plot Placement Status
plt.figure(figsize=(6, 4))
sns.countplot(x='status', data=df)
plt.xticks([0, 1], ['Not Placed', 'Placed'])
plt.title("Placement Status Distribution")
plt.xlabel("Placement Status")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Salary distribution for placed students
placed_df = df[df['status'] == 1]
plt.figure(figsize=(8, 5))
sns.histplot(placed_df['salary'], bins=10, kde=True)
plt.title("Salary Distribution of Placed Students")
plt.xlabel("Salary (INR)")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# Average salary by specialisation
avg_salary = placed_df.groupby('specialisation')['salary'].mean().reset_index()
print("\n💼 Average Salary by Specialisation:")
print(avg_salary)

# Bar plot: Salary by Specialisation
plt.figure(figsize=(8, 5))
sns.barplot(x='specialisation', y='salary', data=avg_salary)
plt.title("Average Salary by Specialisation")
plt.ylabel("Salary (INR)")
plt.xlabel("Specialisation")
plt.tight_layout()
plt.show()

# Export cleaned data
df.to_csv("mba_placement_cleaned.csv", index=False)
print("\n✅ File saved: mba_placement_cleaned.csv")
