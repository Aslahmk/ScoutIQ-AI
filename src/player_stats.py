import pandas as pd

# Load cleaned football events
df = pd.read_csv(
    "data/processed/cleaned_events.csv"
)

# Count each event type for each player
player_stats = df.groupby(
    ["player_id", "player", "team", "type"]
).size().unstack(fill_value=0)

# Convert index into normal columns
player_stats = player_stats.reset_index()

# Select useful scouting attributes
columns = [
    "player_id",
    "player",
    "team",
    "Pass",
    "Shot",
    "Dribble",
    "Pressure",
    "Interception",
    "Duel"
]

player_stats = player_stats.reindex(
    columns=columns,
    fill_value=0
)

# Save player-level statistics
player_stats.to_csv(
    "data/processed/player_stats.csv",
    index=False
)

print(player_stats.head(10))

print("\nTotal players:", len(player_stats))
print("Player statistics saved successfully!")
