import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("Reading Habbit Of Students.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace(" ", "_").str.replace("/", "_").str.replace("__", "_")

# 📊 Frequency of Library Visits
visit_freq = df['How_Frequently_do_you_visit_library'].value_counts()
plt.figure(figsize=(8, 5))
sns.barplot(x=visit_freq.index, y=visit_freq.values)
plt.xticks(rotation=45)
plt.title("Frequency of Library Visits")
plt.ylabel("Number of Students")
plt.xlabel("Visit Frequency")
plt.tight_layout()
plt.show()

# 📚 Preferred Types of Books
book_pref = df['kind_of_books_preffered_for_study'].value_counts()
plt.figure(figsize=(8, 5))
sns.barplot(x=book_pref.index, y=book_pref.values)
plt.xticks(rotation=45)
plt.title("Preferred Types of Study Materials")
plt.ylabel("Number of Students")
plt.xlabel("Book Type")
plt.tight_layout()
plt.show()

# 🕒 Time Spent in College vs Visit Frequency
plt.figure(figsize=(10, 6))
sns.boxplot(x='How_Frequently_do_you_visit_library', y='Average_Time_spent_in_collage', data=df)
plt.xticks(rotation=45)
plt.title("Time Spent in College vs Library Visit Frequency")
plt.ylabel("Average Time Spent")
plt.tight_layout()
plt.show()

# 📖 Impact of COVID-19 on Reading Habits
covid_impact = df['Dose_Covid_19_Pandemic_Affected_Your_Reading_Habits'].value_counts()
plt.figure(figsize=(6, 4))
sns.barplot(x=covid_impact.index, y=covid_impact.values)
plt.title("Impact of COVID-19 on Reading Habits")
plt.ylabel("Number of Students")
plt.xlabel("COVID-19 Effect")
plt.tight_layout()
plt.show()

# 💾 Save cleaned data
df.to_csv("library_usage_trends_cleaned.csv", index=False)
print("\n✅ File saved: library_usage_trends_cleaned.csv")
