from src.llm_client import LLMClient

from src.prompt_builder import (
    SCOUT_SYSTEM_PROMPT,
    build_scouting_prompt
)

# Fictional player profiles for testing
profiles = [

    """
    Player A represents Team A.
    Position: Midfielder.
    Recorded passes: 120.
    Recorded interceptions: 12.
    Recorded shots: 8.
    """,

    """
    Player B represents Team B.
    Position: Forward.
    Recorded passes: 45.
    Recorded shots: 22.
    Recorded interceptions: 2.
    """,

    """
    Player C represents Team C.
    Position: Midfielder.
    Recorded passes: 98.
    Recorded interceptions: 15.
    Recorded shots: 4.
    """
]

# Accept the user's question
query = input("Enter scouting question: ")

# Construct the prompt
prompt = build_scouting_prompt(
    query,
    profiles
)

# Create LLM client
client = LLMClient()

# Generate scouting analysis
answer = client.generate(
    prompt=prompt,
    system_prompt=SCOUT_SYSTEM_PROMPT
)

# Display response
print("\nScoutIQ AI - Scouting Report\n")

print(answer)
