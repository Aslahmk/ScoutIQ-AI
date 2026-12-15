from statsbombpy import sb

# 2022 World Cup final
match_id = 3869685

# Retrieve all recorded events
events = sb.events(match_id=match_id)

# Display selected information
print(events[
    ["player", "team", "type", "minute"]
].head(20))

print("\nTotal events:", len(events))

# Save the original event data
events.to_csv(
    "data/raw/events.csv",
    index=False
)

print("\nEvent dataset saved successfully!")
