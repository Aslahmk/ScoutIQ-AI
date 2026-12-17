import pandas as pd

files = [
    "data/raw/events.csv",
    "data/processed/cleaned_events.csv",
    "data/processed/player_stats.csv",
    "data/processed/player_features.csv"
]

for file in files:

    df = pd.read_csv(file, low_memory=False)

    print("\n" + "=" * 60)

    print("FILE:", file)

    print("Shape:", df.shape)

    print("Columns:", df.columns.tolist())

    if "position" in df.columns:

        print("\nPosition values:")

        print(df["position"].value_counts(dropna=False))

    else:

        print("\nPosition column NOT FOUND")

    if "position_group" in df.columns:

        print("\nPosition groups:")

        print(df["position_group"].value_counts())

    if "match_id" in df.columns:

        print("\nTotal matches:", df["match_id"].nunique())

    if "team" in df.columns:

        print("\nTeams:", df["team"].unique())
