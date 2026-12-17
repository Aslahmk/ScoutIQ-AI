
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "player_stats.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "player_features.csv"
)


# Metrics used for feature engineering
METRICS = [
    "passes",
    "interceptions",
    "shots"
]


# Map dataset columns to standard column names
COLUMN_MAPPING = {
    "Pass": "passes",
    "Shot": "shots",
    "Interception": "interceptions",
    "Dribble": "dribbles",
    "Pressure": "pressures",
    "Duel": "duels"
}


def classify_position(position):

    position = str(position).lower().strip()

    if "goalkeeper" in position:
        return "Goalkeeper"

    elif any(word in position for word in [
        "back", "defender", "defence"
    ]):
        return "Defender"

    elif "midfield" in position:
        return "Midfielder"

    elif any(word in position for word in [
        "forward", "winger", "striker"
    ]):
        return "Forward"

    else:
        return "Unknown"


def build_features():

    # Check whether input dataset exists
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    # Load dataset
    df = pd.read_csv(INPUT_PATH)

    print("Original columns:")
    print(df.columns.tolist())

    # Remove unwanted spaces from column names
    df.columns = df.columns.str.strip()

    # Rename columns to match expected metrics
    df = df.rename(columns=COLUMN_MAPPING)

    # Validate required columns
    required_columns = [
        "player",
        "team",
        *METRICS
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # Handle missing position information
    if "position" not in df.columns:

        df["position"] = "Unknown"

        print(
            "\nWarning: Position information unavailable. "
            "Using Unknown as the position."
        )

    else:

        df["position"] = (
            df["position"].fillna("Unknown")
        )

    # Remove records with missing player or team
    df = df.dropna(
        subset=["player", "team"]
    ).copy()

    # Classify player positions
    df["position_group"] = df["position"].apply(
        classify_position
    )

    # Convert metrics into numeric values
    for metric in METRICS:

        df[metric] = pd.to_numeric(
            df[metric],
            errors="coerce"
        )

    # Remove invalid metric records
    df = df.dropna(subset=METRICS)

    # Remove negative metric values
    df = df[
        (df[METRICS] >= 0).all(axis=1)
    ].copy()

    # Calculate per-90 statistics when minutes are available
    if "minutes_played" in df.columns:

        df["minutes_played"] = pd.to_numeric(
            df["minutes_played"],
            errors="coerce"
        )

        df = df[
            df["minutes_played"] >= 180
        ].copy()

        for metric in METRICS:

            df[f"{metric}_feature"] = (
                df[metric] / df["minutes_played"]
            ) * 90

        df["feature_basis"] = "per_90"

    else:

        # Use recorded event totals
        for metric in METRICS:

            df[f"{metric}_feature"] = df[metric]

        df["feature_basis"] = "recorded_totals"

        print(
            "\nWarning: Minutes played unavailable. "
            "Using recorded event totals."
        )

    # Ensure valid player records exist
    if df.empty:
        raise ValueError(
            "No eligible player records."
        )

    # Reset DataFrame index
    df = df.reset_index(drop=True)

    # Generate unique record IDs
    df["record_id"] = df.index + 1

    # Ensure output directory exists
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save processed features
    df.to_csv(OUTPUT_PATH, index=False)

    # Display results
    print("\nFeature engineering completed.")
    print("Total player records:", len(df))

    print("\nPosition groups:")
    print(df["position_group"].value_counts())

    print("\nFeature basis:")
    print(df["feature_basis"].unique())

    print("\nGenerated features:")
    print(
        df[
            [
                "player",
                "team",
                "position_group",
                "passes_feature",
                "interceptions_feature",
                "shots_feature"
            ]
        ].head()
    )

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    build_features()
