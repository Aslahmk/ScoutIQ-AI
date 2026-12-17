import pandas as pd

from src.feature_engineering import OUTPUT_PATH

from src.position_mapper import get_player_positions


def repair_features():

    features = pd.read_csv(OUTPUT_PATH)

    positions = get_player_positions()

    features["player_id"] = (
        features["player_id"].astype(int)
    )

    features = features.drop(
        columns=["position", "position_group"],
        errors="ignore"
    )

    features = features.merge(
        positions,
        on="player_id",
        how="left",
        validate="one_to_one"
    )

    features["position"] = (
        features["position"].fillna("Unknown")
    )

    features["position_group"] = (
        features["position_group"].fillna("Unknown")
    )

    features.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("Player positions repaired successfully!")

    print("\nTotal players:", len(features))

    print("\nPosition distribution:")

    print(features["position_group"].value_counts())

    print("\nSample records:")

    print(
        features[
            ["player", "team", "position", "position_group"]
        ].head(10).to_string(index=False)
    )


if __name__ == "__main__":

    repair_features()
