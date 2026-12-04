
import os
import time

import requests


class LLMClientError(Exception):
    """Raised when communication with an LLM service fails."""


# ---------------------------------------------------------
# CONFIGURATION HELPER
# ---------------------------------------------------------

def _get_setting(name, default=None):
    """
    Read configuration from environment variables first,
    then from Streamlit Secrets when available.
    """

    value = os.getenv(name)

    if value:
        return value

    try:
        import streamlit as st

        return st.secrets.get(name, default)

    except Exception:
        return default


# ---------------------------------------------------------
# OLLAMA CLIENT
# ---------------------------------------------------------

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
            base_url
            or os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            )
        ).rstrip("/")

        self.timeout = timeout
        self.temperature = temperature

        self.generate_url = f"{self.base_url}/api/generate"

    def generate(self, prompt, response_format=None):
        """
        Generate text using Ollama.

        response_format can request JSON output when needed.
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

        if response_format:
            payload["format"] = "json"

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


# ---------------------------------------------------------
# GROQ ERROR DETAILS
# ---------------------------------------------------------

def _get_groq_error_details(response):
    """
    Extract useful error information and rate-limit headers
    from a Groq API response.
    """

    try:
        data = response.json()
        error = data.get("error", {})

        if isinstance(error, dict):
            message = error.get("message", str(error))
        else:
            message = str(error)

    except (ValueError, AttributeError):
        message = response.text[:500]

    headers = response.headers

    rate_limit_info = {
        "retry_after": headers.get("retry-after"),
        "remaining_requests": headers.get(
            "x-ratelimit-remaining-requests"
        ),
        "remaining_tokens": headers.get(
            "x-ratelimit-remaining-tokens"
        ),
        "reset_requests": headers.get(
            "x-ratelimit-reset-requests"
        ),
        "reset_tokens": headers.get(
            "x-ratelimit-reset-tokens"
        ),
    }

    return message, rate_limit_info


# ---------------------------------------------------------
# GROQ CLIENT
# ---------------------------------------------------------

class GroqClient:
    """
    Client for communicating with Groq's OpenAI-compatible API.

    Includes bounded retry handling for HTTP 429 responses.
    """

    def __init__(
        self,
        api_key=None,
        model=None,
        base_url="https://api.groq.com/openai/v1",
        timeout=120,
        temperature=0.1,
        max_retries=2,
        max_retry_wait=10,
    ):
        self.api_key = api_key or _get_setting("GROQ_API_KEY")

        if not self.api_key:
            raise LLMClientError(
                "Groq API key is missing. Configure GROQ_API_KEY "
                "in your environment or Streamlit Secrets."
            )

        self.model = model or _get_setting(
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        )

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.max_retries = max_retries
        self.max_retry_wait = max_retry_wait

        self.generate_url = (
            f"{self.base_url}/chat/completions"
        )

    def generate(self, prompt, response_format=None):
        """
        Generate text using Groq.

        response_format can request JSON output from the model.

        HTTP 429 responses are retried only when Groq provides
        a short, numeric Retry-After header.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": self.temperature,
            "stream": False,
        }

        if response_format:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # -------------------------------------------------
        # API REQUEST WITH RATE-LIMIT RETRY
        # -------------------------------------------------

        result = None

        for attempt in range(self.max_retries + 1):

            try:
                response = requests.post(
                    self.generate_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )

                # -----------------------------------------
                # HANDLE HTTP 429
                # -----------------------------------------

                if response.status_code == 429:

                    error_message, rate_info = (
                        _get_groq_error_details(response)
                    )

                    retry_after = rate_info["retry_after"]

                    wait_seconds = None

                    if retry_after:
                        try:
                            wait_seconds = float(retry_after)
                        except (TypeError, ValueError):
                            wait_seconds = None

                    # Retry only when Groq provides a
                    # short, usable Retry-After value.
                    if (
                        attempt < self.max_retries
                        and wait_seconds is not None
                        and 0 < wait_seconds <= self.max_retry_wait
                    ):
                        print(
                            f"Groq rate limit reached. "
                            f"Retrying in {wait_seconds} seconds "
                            f"(attempt {attempt + 1})."
                        )

                        time.sleep(wait_seconds)
                        continue

                    raise LLMClientError(
                        "Groq returned HTTP error: 429. "
                        f"Details: {error_message}. "
                        f"Rate-limit information: {rate_info}"
                    )

                response.raise_for_status()

                result = response.json()
                break

            except requests.exceptions.Timeout as exc:
                raise LLMClientError(
                    f"Groq request timed out after "
                    f"{self.timeout} seconds."
                ) from exc

            except requests.exceptions.ConnectionError as exc:
                raise LLMClientError(
                    "Could not connect to the Groq API."
                ) from exc

            except requests.exceptions.HTTPError as exc:

                status_code = (
                    exc.response.status_code
                    if exc.response is not None
                    else "unknown"
                )

                details = ""

                if exc.response is not None:
                    details, _ = _get_groq_error_details(
                        exc.response
                    )

                raise LLMClientError(
                    f"Groq returned HTTP error: {status_code}. "
                    "Check your API key, model ID, and API limits. "
                    f"Details: {details}"
                ) from exc

            except requests.exceptions.RequestException as exc:
                raise LLMClientError(
                    f"Groq request failed: {exc}"
                ) from exc

            except ValueError as exc:
                raise LLMClientError(
                    "Groq returned an invalid JSON response."
                ) from exc

        if result is None:
            raise LLMClientError(
                "Groq request failed after retry attempts."
            )

        # -------------------------------------------------
        # VALIDATE GROQ RESPONSE
        # -------------------------------------------------

        if not isinstance(result, dict):
            raise LLMClientError(
                "Groq returned an unexpected response format."
            )

        choices = result.get("choices")

        if not isinstance(choices, list) or not choices:
            raise LLMClientError(
                "Groq response does not contain any completion choices."
            )

        message = choices[0].get("message", {})
        generated_text = message.get("content")

        if not isinstance(generated_text, str):
            raise LLMClientError(
                "Groq response does not contain generated text."
            )

        usage = result.get("usage") or {}

        return {
            "answer": generated_text.strip(),
            "model": result.get("model", self.model),
            "done": True,
            "total_duration": None,
            "prompt_eval_count": usage.get("prompt_tokens"),
            "eval_count": usage.get("completion_tokens"),
        }


# ---------------------------------------------------------
# LLM CLIENT FACTORY
# ---------------------------------------------------------

def create_llm_client(provider=None):
    """
    Create the configured LLM client.

    Ollama is the default provider.
    Set LLM_PROVIDER=groq to use Groq.
    """

    selected_provider = (
        provider or _get_setting("LLM_PROVIDER", "ollama")
    ).strip().lower()

    if selected_provider == "ollama":
        return OllamaClient()

    if selected_provider == "groq":
        return GroqClient()

    raise ValueError(
        f"Unsupported LLM provider: {selected_provider}. "
        "Supported providers are 'ollama' and 'groq'."
    )


# ---------------------------------------------------------
# STANDALONE TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    client = create_llm_client()

    test_prompt = (
        "Explain the difference between a regulatory "
        "requirement and regulatory guidance."
    )

    try:
        result = client.generate(test_prompt)

        print("\n========== LLM RESPONSE ==========")
        print("Provider:", type(client).__name__)
        print("Model:", result["model"])
        print("\nAnswer:")
        print(result["answer"])
        print("\n==================================")

    except LLMClientError as exc:
        print(f"LLM Error: {exc}")
