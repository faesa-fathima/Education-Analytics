import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 📥 Load the synthetic dataset
df = pd.read_csv("teacher_student_scores.csv")

# 🧼 Ensure score column is numeric
df['score'] = pd.to_numeric(df['score'], errors='coerce')
df.dropna(subset=['teacher_name', 'score'], inplace=True)

# 🎯 Define Pass/Fail (threshold = 50)
df['performance'] = df['score'].apply(lambda x: 'Pass' if x >= 50 else 'Fail')

# 📊 Group by teacher and aggregate
teacher_summary = df.groupby('teacher_name').agg(
    avg_score=('score', 'mean'),
    num_students=('score', 'count'),
    pass_rate=('performance', lambda x: (x == 'Pass').mean() * 100)
).reset_index()

# 🖨️ Print summary table
print("📋 Teacher Performance Summary:")
print(teacher_summary)

# 📈 Plot: Average Score by Teacher
plt.figure(figsize=(10, 6))
sns.barplot(data=teacher_summary.sort_values('avg_score', ascending=False),
            x='teacher_name', y='avg_score')
plt.title("Average Student Score by Teacher")
plt.ylabel("Average Score")
plt.xlabel("Teacher")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 📈 Plot: Pass Rate by Teacher
plt.figure(figsize=(10, 6))
sns.barplot(data=teacher_summary.sort_values('pass_rate', ascending=False),
            x='teacher_name', y='pass_rate')
plt.title("Student Pass Rate by Teacher")
plt.ylabel("Pass Rate (%)")
plt.xlabel("Teacher")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 💾 Save results for Power BI
df.to_csv("teacher_student_scores_labeled.csv", index=False)
teacher_summary.to_csv("teacher_performance_summary.csv", index=False)

print("✅ Saved: teacher_student_scores_labeled.csv")
print("✅ Saved: teacher_performance_summary.csv")
