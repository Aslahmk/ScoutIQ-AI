import pandas as pd

df = pd.read_csv(
    "data/processed/player_stats.csv"
)

print("Welcome to ScoutIQ AI")

print("\nAvailable scouting metrics:")
print("1. Pass")
print("2. Shot")
print("3. Dribble")
print("4. Pressure")
print("5. Interception")
print("6. Duel")

metrics = {
    "1": "Pass",
    "2": "Shot",
    "3": "Dribble",
    "4": "Pressure",
    "5": "Interception",
    "6": "Duel"
}

choice = input("\nSelect a metric: ")

if choice in metrics:

    metric = metrics[choice]

    results = df.sort_values(
        by=metric,
        ascending=False
    ).head(5)

    print("\nTop 5 players by", metric)

    print(results[
        ["player", "team", metric]
    ].to_string(index=False))

else:
    print("Invalid selection.")
