import pandas as pd

# Load our saved dataset
df = pd.read_csv("data/raw/events.csv")

print("Dataset dimensions:")
print(df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate event IDs:")
print(df["id"].duplicated().sum())

# Remove repeated event IDs
df = df.drop_duplicates(subset=["id"])

# Keep events associated with players
df = df.dropna(subset=["player"])

# Save cleaned dataset
df.to_csv(
    "data/processed/cleaned_events.csv",
    index=False
)

print("\nCleaned dataset saved!")
print("Remaining events:", len(df))
