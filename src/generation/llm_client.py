
import os

import requests


class LLMClientError(Exception):
    """Raised when communication with the LLM service fails."""


class OllamaClient:
    """
    Client for communicating with a locally running Ollama model.
    """

    def __init__(
        self,
        model=None,
        base_url=None,
        timeout=120,
        temperature=0.1,
    ):
        self.model = model or os.getenv(
            "OLLAMA_MODEL", "llama3.2:latest"
        )

        self.base_url = (
            base_url or os.getenv(
                "OLLAMA_BASE_URL", "http://localhost:11434"
            )
        ).rstrip("/")

        self.timeout = timeout
        self.temperature = temperature

        self.generate_url = f"{self.base_url}/api/generate"

    def generate(self, prompt):
        """
        Send a prompt to Ollama and return the generated response.

        Returns:
            dict: Generated text and model metadata.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
            },
        }

        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()

            result = response.json()

        except requests.exceptions.Timeout as exc:
            raise LLMClientError(
                f"Ollama request timed out after {self.timeout} seconds."
            ) from exc

        except requests.exceptions.ConnectionError as exc:
            raise LLMClientError(
                "Could not connect to Ollama. "
                "Make sure Ollama is running."
            ) from exc

        except requests.exceptions.HTTPError as exc:
            status_code = (
                exc.response.status_code
                if exc.response is not None
                else "unknown"
            )

            raise LLMClientError(
                f"Ollama returned HTTP error: {status_code}"
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise LLMClientError(
                f"Ollama request failed: {exc}"
            ) from exc

        except ValueError as exc:
            raise LLMClientError(
                "Ollama returned an invalid JSON response."
            ) from exc

        if not isinstance(result, dict):
            raise LLMClientError(
                "Ollama returned an unexpected response format."
            )

        generated_text = result.get("response")

        if not isinstance(generated_text, str):
            raise LLMClientError(
                "Ollama response does not contain generated text."
            )

        return {
            "answer": generated_text.strip(),
            "model": result.get("model", self.model),
            "done": result.get("done", False),
            "total_duration": result.get("total_duration"),
            "prompt_eval_count": result.get("prompt_eval_count"),
            "eval_count": result.get("eval_count"),
        }


if __name__ == "__main__":
    client = OllamaClient()

    test_prompt = (
        "Explain the difference between a regulatory "
        "requirement and regulatory guidance."
    )

    try:
        result = client.generate(test_prompt)

        print("\n========== OLLAMA RESPONSE ==========")
        print("Model:", result["model"])
        print("\nAnswer:")
        print(result["answer"])
        print("\n=====================================")

    except LLMClientError as exc:
        print(f"LLM Error: {exc}")
