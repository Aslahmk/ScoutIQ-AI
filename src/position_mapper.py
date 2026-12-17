from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

EVENTS_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_events.csv"
)


def classify_position(position):

    if pd.isna(position):
        return "Unknown"

    position = str(position).strip().lower()

    if "goalkeeper" in position:
        return "Goalkeeper"

    if "back" in position:
        return "Defender"

    if "midfield" in position:
        return "Midfielder"

    if "forward" in position or "wing" in position:
        return "Forward"

    return "Unknown"


def get_player_positions():

    events = pd.read_csv(
        EVENTS_PATH,
        low_memory=False
    )

    positions = events[
        ["player_id", "position"]
    ].dropna().copy()

    positions["player_id"] = (
        positions["player_id"].astype(int)
    )

    position_counts = (
        positions
        .groupby(["player_id", "position"])
        .size()
        .reset_index(name="event_count")
    )

    primary_positions = (
        position_counts
        .sort_values(
            ["event_count", "position"],
            ascending=[False, True]
        )
        .drop_duplicates(
            subset="player_id",
            keep="first"
        )
        .copy()
    )

    primary_positions["position_group"] = (
        primary_positions["position"]
        .apply(classify_position)
    )

    return primary_positions[
        ["player_id", "position", "position_group"]
    ]


if __name__ == "__main__":

    result = get_player_positions()

    print(result.to_string(index=False))

    print("\nTotal players:", len(result))

    print("\nPosition distribution:")

    print(result["position_group"].value_counts())
