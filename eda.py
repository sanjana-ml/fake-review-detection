import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/reviews.csv")

print("\n===== DATASET OVERVIEW =====")
print(df.head())

print("\n===== COLUMN NAMES =====")
print(df.columns)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATES =====")
print(df.duplicated().sum())

# Drop missing + duplicates
df = df.dropna()
df = df.drop_duplicates()

# Use correct columns
TEXT_COL = "text_"
LABEL_COL = "label"

df = df[[TEXT_COL, LABEL_COL]]

# Convert rating → binary
df_model[LABEL_COL] = df_model[LABEL_COL].apply(lambda x: 1 if x == "OR" else 0)

print("\n===== AFTER CLEANING =====")
print(df.head())

# Plot distribution
df[LABEL_COL].value_counts().plot(kind='bar')
plt.title("Class Distribution (0=Fake, 1=Real)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()