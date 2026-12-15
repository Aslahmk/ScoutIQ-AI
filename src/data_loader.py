from statsbombpy import sb

# Retrieve 2022 FIFA World Cup matches
matches = sb.matches(
    competition_id=43,
    season_id=106
)

# Select important columns
selected_matches = matches[
    [
        "match_id",
        "match_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score"
    ]
]

print(selected_matches.head(10))

print("\nTotal matches:", len(matches))

# Save the dataset
selected_matches.to_csv(
    "data/raw/matches.csv",
    index=False
)

print("\nMatch dataset saved successfully!")
