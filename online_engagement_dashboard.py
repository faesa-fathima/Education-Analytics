import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 📥 Load dataset
df = pd.read_csv("Courses.csv", low_memory=False)

# 📌 Rename columns for clarity
df.rename(columns={
    'ndays_act': 'login_days',
    'nevents': 'time_spent_hrs',
    'nplay_video': 'videos_watched',
    'nchapters': 'quizzes_taken',
    'nforum_posts': 'forum_posts',
    'grade': 'completion_rate'
}, inplace=True)

# 🧹 Replace missing grades with 0
df['completion_rate'] = pd.to_numeric(df['completion_rate'], errors='coerce').fillna(0)

# 🧮 Create Engagement Score
df['engagement_score'] = (
    df['login_days'] * 0.2 +
    df['time_spent_hrs'] * 0.2 +
    df['videos_watched'] * 0.2 +
    df['quizzes_taken'] * 0.2 +
    df['forum_posts'] * 0.2
)

# 📊 Describe summary
print("📋 Engagement Summary:")
print(df[['login_days', 'time_spent_hrs', 'videos_watched', 'quizzes_taken', 'forum_posts', 'completion_rate', 'engagement_score']].describe())

# 📈 Histogram: Engagement Score
plt.figure(figsize=(10, 5))
sns.histplot(df['engagement_score'], bins=30, kde=True)
plt.title("Distribution of Engagement Scores")
plt.xlabel("Engagement Score")
plt.tight_layout()
plt.show()

# 📈 Scatter: Engagement Score vs Completion Rate
plt.figure(figsize=(8, 6))
sns.scatterplot(x='engagement_score', y='completion_rate', data=df)
plt.title("Engagement Score vs Completion Rate")
plt.xlabel("Engagement Score")
plt.ylabel("Completion Rate (Grade)")
plt.tight_layout()
plt.show()

# 💾 Save for Power BI
df.to_csv("engagement_dashboard_data.csv", index=False)
print("✅ File saved: engagement_dashboard_data.csv")
