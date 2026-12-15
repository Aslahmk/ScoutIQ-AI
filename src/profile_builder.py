import pandas as pd

# Load player statistics
df = pd.read_csv("data/processed/player_stats.csv")


def create_profile(row):

    profile = (
        f"{row['player']} plays for {row['team']}. "
        f"Recorded {row['Pass']} passes, "
        f"{row['Shot']} shots, "
        f"{row['Dribble']} dribbles, "
        f"{row['Pressure']} pressures, "
        f"{row['Interception']} interceptions "
        f"and {row['Duel']} duels. "
    )

    # Add descriptions based on event counts
    if row["Pass"] >= 40:
        profile += "High passing activity. "

    if row["Shot"] >= 3:
        profile += "Frequent shooting activity. "

    if row["Dribble"] >= 3:
        profile += "Frequent dribbling activity. "

    if row["Pressure"] >= 10:
        profile += "Frequent pressing activity. "

    if row["Interception"] >= 2:
        profile += "Active defensive interception activity. "

    if row["Duel"] >= 5:
        profile += "Frequent involvement in duels. "

    return profile


# Generate a profile for every player
df["profile"] = df.apply(create_profile, axis=1)

# Save the new dataset
df.to_csv(
    "data/processed/player_profiles.csv",
    index=False
)

print(df[["player", "profile"]].head().to_string(index=False))

print("\nTotal profiles:", len(df))
print("Player profiles generated successfully!")
