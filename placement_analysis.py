import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("placementdata.csv")

# Map placement status to binary
df['PlacementStatus'] = df['PlacementStatus'].map({'Placed': 1, 'NotPlaced': 0})

# Create summary statistics
print("\n📊 Placement Summary:")
print(df['PlacementStatus'].value_counts(normalize=True) * 100)

# Visualize Placement Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='PlacementStatus')
plt.xticks([0, 1], ['Not Placed', 'Placed'])
plt.title("Placement Status Distribution")
plt.ylabel("Number of Students")
plt.xlabel("Placement Status")
plt.tight_layout()
plt.show()

# Correlation with placement
correlation = df.corr(numeric_only=True)['PlacementStatus'].sort_values(ascending=False)
print("\n📈 Correlation with Placement Status:")
print(correlation)

# Plot top factors influencing placement
plt.figure(figsize=(10, 6))
correlation.drop('PlacementStatus').plot(kind='bar')
plt.title("Feature Correlation with Placement Status")
plt.ylabel("Correlation")
plt.tight_layout()
plt.show()

# Save processed dataset
output_file = "placement_analysis_data.csv"
df.to_csv(output_file, index=False)
print(f"\n✅ File saved: {output_file}")
