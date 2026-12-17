
import requests


class LLMClient:

    def __init__(
        self,
        model="llama3.2:3b",
        base_url="http://localhost:11434",
        timeout=180
    ):

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        self.last_generation_info = {}

    def generate(
        self,
        prompt,
        system_prompt="You are a helpful assistant.",
        temperature=0.1,
        max_tokens=256
    ):

        self.last_generation_info = {}

        # Validate inputs
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")

        if temperature < 0:
            raise ValueError("Temperature cannot be negative")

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

            "keep_alive": "10m",

            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": 0.9,
                "top_k": 40,
                "repeat_penalty": 1.15,
                "repeat_last_n": 128,
                "num_ctx": 4096
            }
        }

        try:

            response = requests.post(
                url,
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            result = response.json()

            # Extract generated answer
            message = result.get("message", {})

            answer = message.get("content", "")

            if not isinstance(answer, str):
                raise RuntimeError(
                    "Ollama returned an invalid response"
                )

            answer = answer.strip()

            if not answer:
                raise RuntimeError(
                    "Ollama returned an empty response"
                )

            # Extract generation metrics
            eval_count = result.get("eval_count", 0)

            eval_duration = (
                result.get("eval_duration", 0) / 1e9
            )

            tokens_per_second = (
                eval_count / eval_duration
                if eval_duration > 0
                else 0.0
            )

            self.last_generation_info = {
                "model": result.get("model", self.model),

                "done": result.get("done", False),

                "done_reason": result.get(
                    "done_reason", "unknown"
                ),

                "prompt_tokens": result.get(
                    "prompt_eval_count", 0
                ),

                "generated_tokens": eval_count,

                "load_time": (
                    result.get("load_duration", 0) / 1e9
                ),

                "prompt_eval_time": (
                    result.get(
                        "prompt_eval_duration", 0
                    ) / 1e9
                ),

                "generation_time": eval_duration,

                "total_time": (
                    result.get("total_duration", 0) / 1e9
                ),

                "tokens_per_second": tokens_per_second
            }

            if self.last_generation_info["done_reason"] == "length":

                print(
                    "Warning: Generation reached "
                    "the maximum token limit."
                )

            return answer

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

    def get_generation_info(self):

        return self.last_generation_info.copy()


if __name__ == "__main__":

    client = LLMClient()

    answer = client.generate(
        prompt=(
            "Explain football scouting "
            "in three short sentences."
        ),
        system_prompt=(
            "You are a football analyst. "
            "Be concise and avoid repetition."
        )
    )

    print("\nGENERATED ANSWER")
    print("-" * 50)

    print(answer)

    print("\nGENERATION METRICS")
    print("-" * 50)

    for key, value in client.get_generation_info().items():

        if isinstance(value, float):

            print(f"{key}: {value:.3f}")

        else:

            print(f"{key}: {value}")
