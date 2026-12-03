
import pytest
import requests

from unittest.mock import Mock, patch

from src.generation.llm_client import (
    OllamaClient,
    LLMClientError,
)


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
