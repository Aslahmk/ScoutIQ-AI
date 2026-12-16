import pandas as pd

from src.llm_client import LLMClient

from src.prompt_builder import (
    SCOUT_SYSTEM_PROMPT,
    build_scouting_prompt
)

# Load real football player profiles
df = pd.read_csv(
    "data/processed/player_profiles.csv"
)

# Accept a player name
player_name = input("Enter player name: ").strip()

if not player_name:

    print("Please enter a valid player name.")

else:

    # Find matching player profiles
    matches = df[
        df["player"].str.contains(
            player_name,
            case=False,
            regex=False,
            na=False
        )
    ]

    if matches.empty:

        print("Player not found in dataset.")

    else:

        # Extract matching text profiles
        profiles = (
            matches["profile"]
            .dropna()
            .astype(str)
            .head(3)
            .tolist()
        )

        if not profiles:

            print("No valid player profiles found.")

        else:

            query = (
                f"Summarize the available scouting "
                f"information for {player_name}."
            )

            prompt = build_scouting_prompt(
                query,
                profiles
            )

            client = LLMClient()

            answer = client.generate(
                prompt=prompt,
                system_prompt=SCOUT_SYSTEM_PROMPT
            )

            print("\nScoutIQ AI - Player Analysis\n")

            print(answer)
