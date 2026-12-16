import requests


class LLMClient:

    def __init__(
        self,
        model="llama3.2:3b",
        base_url="http://localhost:11434"
    ):

        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        prompt,
        system_prompt="You are a helpful assistant.",
        temperature=0.2
    ):

        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,

            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            "stream": False,

            "options": {
                "temperature": temperature,
                "num_predict": 512
            }
        }

        try:

            response = requests.post(
                url,
                json=payload,
                timeout=180
            )

            response.raise_for_status()

            result = response.json()

            return result["message"]["content"]

        except requests.exceptions.ConnectionError as error:

            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Check whether the server is running."
            ) from error

        except requests.exceptions.Timeout as error:

            raise RuntimeError(
                "LLM request timed out."
            ) from error

        except requests.exceptions.RequestException as error:

            raise RuntimeError(
                f"LLM request failed: {error}"
            ) from error


if __name__ == "__main__":

    client = LLMClient()

    answer = client.generate(
        prompt="What is football scouting?",
        system_prompt="You are a football analyst."
    )

    print(answer)
