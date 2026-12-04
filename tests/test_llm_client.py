
import pytest
import requests

from unittest.mock import Mock, patch

from src.generation.llm_client import (
    OllamaClient,
    GroqClient,
    LLMClientError,
    create_llm_client,
)


# ---------------------------------------------------------
# OLLAMA TESTS
# ---------------------------------------------------------

@pytest.fixture
def client():
    return OllamaClient(
        model="llama3.2:latest",
        base_url="http://localhost:11434",
        timeout=120,
        temperature=0.1,
    )


def test_client_initialization(client):
    assert client.model == "llama3.2:latest"
    assert client.base_url == "http://localhost:11434"
    assert client.timeout == 120


@patch("src.generation.llm_client.requests.post")
def test_successful_generation(mock_post, client):

    mock_response = Mock()

    mock_response.json.return_value = {
        "model": "llama3.2:latest",
        "response": "Regulatory requirements are binding.",
        "done": True,
        "total_duration": 1000000,
        "prompt_eval_count": 25,
        "eval_count": 12,
    }

    mock_post.return_value = mock_response

    result = client.generate("Explain regulatory requirements.")

    assert result["answer"] == (
        "Regulatory requirements are binding."
    )

    assert result["model"] == "llama3.2:latest"
    assert result["done"] is True
    assert result["eval_count"] == 12

    mock_post.assert_called_once()


def test_empty_prompt_raises_error(client):

    with pytest.raises(ValueError):
        client.generate("")


def test_whitespace_prompt_raises_error(client):

    with pytest.raises(ValueError):
        client.generate("   ")


@patch("src.generation.llm_client.requests.post")
def test_connection_error(mock_post, client):

    mock_post.side_effect = requests.exceptions.ConnectionError()

    with pytest.raises(LLMClientError, match="Could not connect"):
        client.generate("Test prompt")


@patch("src.generation.llm_client.requests.post")
def test_timeout_error(mock_post, client):

    mock_post.side_effect = requests.exceptions.Timeout()

    with pytest.raises(LLMClientError, match="timed out"):
        client.generate("Test prompt")


@patch("src.generation.llm_client.requests.post")
def test_http_error(mock_post, client):

    mock_response = Mock()
    mock_response.status_code = 404

    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError(
            response=mock_response
        )
    )

    mock_post.return_value = mock_response

    with pytest.raises(LLMClientError, match="404"):
        client.generate("Test prompt")


@patch("src.generation.llm_client.requests.post")
def test_invalid_json_response(mock_post, client):

    mock_response = Mock()

    mock_response.raise_for_status.return_value = None

    mock_response.json.side_effect = ValueError(
        "Invalid JSON"
    )

    mock_post.return_value = mock_response

    with pytest.raises(LLMClientError, match="invalid JSON"):
        client.generate("Test prompt")


@patch("src.generation.llm_client.requests.post")
def test_missing_generated_text(mock_post, client):

    mock_response = Mock()

    mock_response.raise_for_status.return_value = None

    mock_response.json.return_value = {
        "model": "llama3.2:latest",
        "done": True,
    }

    mock_post.return_value = mock_response

    with pytest.raises(LLMClientError, match="generated text"):
        client.generate("Test prompt")


@patch("src.generation.llm_client.requests.post")
def test_request_payload(mock_post, client):

    mock_response = Mock()

    mock_response.json.return_value = {
        "response": "Test answer",
    }

    mock_post.return_value = mock_response

    client.generate("Test question")

    args, kwargs = mock_post.call_args

    assert args[0] == (
        "http://localhost:11434/api/generate"
    )

    assert kwargs["json"]["model"] == "llama3.2:latest"
    assert kwargs["json"]["prompt"] == "Test question"
    assert kwargs["json"]["stream"] is False
    assert kwargs["json"]["options"]["temperature"] == 0.1
    assert kwargs["timeout"] == 120


# ---------------------------------------------------------
# GROQ TESTS
# ---------------------------------------------------------

@pytest.fixture
def groq_client():
    return GroqClient(
        api_key="test-api-key",
        model="openai/gpt-oss-20b",
        timeout=120,
        temperature=0.1,
    )


def test_groq_client_initialization(groq_client):

    assert groq_client.api_key == "test-api-key"
    assert groq_client.model == "openai/gpt-oss-20b"

    assert groq_client.generate_url == (
        "https://api.groq.com/openai/v1/chat/completions"
    )

    assert groq_client.timeout == 120


@patch("src.generation.llm_client.requests.post")
def test_groq_successful_generation(mock_post, groq_client):

    mock_response = Mock()

    mock_response.json.return_value = {
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "message": {
                    "content": (
                        "Regulatory requirements are binding."
                    )
                }
            }
        ],
        "usage": {
            "prompt_tokens": 25,
            "completion_tokens": 12,
        },
    }

    mock_post.return_value = mock_response

    result = groq_client.generate(
        "Explain regulatory requirements."
    )

    assert result["answer"] == (
        "Regulatory requirements are binding."
    )

    assert result["model"] == "openai/gpt-oss-20b"
    assert result["done"] is True
    assert result["total_duration"] is None
    assert result["prompt_eval_count"] == 25
    assert result["eval_count"] == 12


@patch("src.generation.llm_client.requests.post")
def test_groq_request_payload(mock_post, groq_client):

    mock_response = Mock()

    mock_response.json.return_value = {
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "message": {
                    "content": "Test answer"
                }
            }
        ],
    }

    mock_post.return_value = mock_response

    groq_client.generate("Test question")

    args, kwargs = mock_post.call_args

    assert args[0] == (
        "https://api.groq.com/openai/v1/chat/completions"
    )

    assert kwargs["headers"]["Authorization"] == (
        "Bearer test-api-key"
    )

    assert kwargs["json"]["model"] == "openai/gpt-oss-20b"

    assert kwargs["json"]["messages"] == [
        {
            "role": "user",
            "content": "Test question",
        }
    ]

    assert kwargs["json"]["temperature"] == 0.1
    assert kwargs["json"]["stream"] is False
    assert kwargs["timeout"] == 120


@patch("src.generation.llm_client.requests.post")
def test_groq_json_response_format(mock_post, groq_client):

    mock_response = Mock()

    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": (
                        '{"verdict": "SUPPORTED", '
                        '"reason": "Evidence supports the claim."}'
                    )
                }
            }
        ]
    }

    mock_post.return_value = mock_response

    groq_client.generate(
        "Verify this claim.",
        response_format={"type": "json_object"},
    )

    _, kwargs = mock_post.call_args

    assert kwargs["json"]["response_format"] == {
        "type": "json_object"
    }



def test_groq_missing_api_key(monkeypatch):

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    # Prevent tests from reading actual Streamlit Secrets.
    monkeypatch.setattr(
        "src.generation.llm_client._get_setting",
        lambda name, default=None: default,
    )

    with pytest.raises(
        LLMClientError,
        match="API key is missing",
    ):
        GroqClient()



def test_groq_empty_prompt(groq_client):

    with pytest.raises(ValueError):
        groq_client.generate("")


@patch("src.generation.llm_client.requests.post")
def test_groq_connection_error(mock_post, groq_client):

    mock_post.side_effect = (
        requests.exceptions.ConnectionError()
    )

    with pytest.raises(
        LLMClientError,
        match="Could not connect",
    ):
        groq_client.generate("Test prompt")


@patch("src.generation.llm_client.requests.post")
def test_groq_http_error(mock_post, groq_client):

    mock_response = Mock()
    mock_response.status_code = 401

    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError(
            response=mock_response
        )
    )

    mock_post.return_value = mock_response

    with pytest.raises(
        LLMClientError,
        match="401",
    ):
        groq_client.generate("Test prompt")


@patch("src.generation.llm_client.requests.post")
def test_groq_missing_completion_choices(
    mock_post,
    groq_client,
):

    mock_response = Mock()

    mock_response.json.return_value = {
        "choices": []
    }

    mock_post.return_value = mock_response

    with pytest.raises(
        LLMClientError,
        match="completion choices",
    ):
        groq_client.generate("Test prompt")


# ---------------------------------------------------------
# PROVIDER FACTORY TESTS
# ---------------------------------------------------------


def test_ollama_is_default_provider(monkeypatch):

    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    # Isolate the test from actual Streamlit Secrets.
    monkeypatch.setattr(
        "src.generation.llm_client._get_setting",
        lambda name, default=None: default,
    )

    client = create_llm_client()

    assert isinstance(client, OllamaClient)



def test_groq_can_be_selected_explicitly(monkeypatch):

    monkeypatch.setenv(
        "GROQ_API_KEY",
        "test-api-key",
    )

    client = create_llm_client(provider="groq")

    assert isinstance(client, GroqClient)


def test_ollama_can_be_selected_explicitly():

    client = create_llm_client(provider="ollama")

    assert isinstance(client, OllamaClient)


def test_unsupported_provider_raises_error():

    with pytest.raises(
        ValueError,
        match="Unsupported LLM provider",
    ):
        create_llm_client(provider="unsupported")
