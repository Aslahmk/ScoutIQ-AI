
import requests

# Ollama API endpoint
url = "http://localhost:11434/api/generate"

# Request body
payload = {
    "model": "llama3.2:3b",
    "prompt": "Explain football scouting in simple words.",
    "stream": False
}

# Send request to Ollama
response = requests.post(
    url,
    json=payload,
    timeout=180
)

# Check for HTTP errors
response.raise_for_status()

# Convert JSON response into a dictionary
result = response.json()

# Display generated answer
print(result["response"])
