"""Real SDK serialization contracts using a mock HTTP transport, no network."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import httpx
import pytest
from openai import OpenAI, BadRequestError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.gpt import GPTModel, REQUEST_TIMEOUT_SECONDS, response_format_for_schema
from native_goal_feedback import response_schema


FINAL = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["stop"]},
    "answer": {"type": "integer"}, "reasoning": {"type": "string"}},
    "required": ["action", "answer", "reasoning"], "additionalProperties": False}
CONTINUING = {"type": "object", "properties": {
    "action": {"type": "string"}, "outcome_review": {"type": "object", "properties": {
        "prediction_check": {"type": "string", "enum": ["supported", "unclear", "not_applicable"]}},
        "required": ["prediction_check"], "additionalProperties": False},
    "goal_update": {"type": "object"}, "expected_visible_change": {"type": "string"}},
    "required": ["action", "outcome_review", "goal_update", "expected_visible_change"],
    "additionalProperties": False}


def client_for(handler):
    model = GPTModel.__new__(GPTModel); model.model = "qwen3.8-27b"
    model.client = OpenAI(api_key="unit-test-not-a-credential", base_url="http://unit.test/v1",
                         http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return model


def completion(content='{"action":"stop","answer":2,"reasoning":"test"}', finish="stop"):
    return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0,
        "model": "qwen3.8-27b", "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
        "finish_reason": finish}], "usage": {"prompt_tokens": 10, "completion_tokens": 20,
        "total_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 5}}})


@pytest.mark.parametrize("schema", [CONTINUING, FINAL,
    response_schema(FINAL), response_schema(FINAL, final_only=True), response_schema(FINAL, followup=True),
    response_schema(None, submission_domain={'type':'string','enum':['left','right']},
                    action_domain={'type':'string','enum':['move_up','put_on_slope']}),
    response_schema(None, final_only=True, submission_domain={'type':'string','enum':['left','right']}),
    response_schema(None, followup=True, submission_domain={'type':'string','enum':['left','right']}),
    {"type": "object", "properties": {
    "answer": {"type": "string"}, "confidence": {"type": "number"}}}])
def test_schema_reaches_serialized_http_body(schema):
    requests, records = [], []
    def send(request):
        assert str(request.url) == "http://unit.test/v1/chat/completions"
        requests.append(json.loads(request.content)); return completion()
    old = deepcopy(schema); model = client_for(send)
    try:
        model.generate_json(contents=["test"], system_instruction="JSON", response_schema=schema,
            enable_thinking=True, reasoning_effort="medium", attempt_observer=records.append)
    finally: model.client.close()
    wire = requests[0]
    assert wire["response_format"] == {"type": "json_schema", "json_schema": {"name": "decision", "schema": schema}}
    assert records[0]["request"]["response_format"] == wire["response_format"]
    assert wire["reasoning_effort"] == "medium"
    assert wire["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "medium"}
    assert "guided_json" not in wire and schema == old


def test_schema_not_given_preserves_plain_json_mode():
    assert response_format_for_schema(None) == {"type": "json_object"}
    copied = response_format_for_schema(FINAL)
    copied["json_schema"]["schema"]["required"].append("mutation")
    assert "mutation" not in FINAL["required"]


def test_xhigh_thinking_sampling_reaches_actual_wire():
    requests = []
    def send(request):
        requests.append(json.loads(request.content)); return completion()
    model = client_for(send)
    try:
        model.generate_json(contents=["test"], system_instruction="JSON", response_schema=FINAL,
            max_output_tokens=40960, temperature=.2, top_p=.9,
            enable_thinking=True, reasoning_effort="xhigh")
    finally: model.client.close()
    wire = requests[0]
    assert wire["max_completion_tokens"] == 40960
    assert wire["temperature"] == .2 and wire["top_p"] == .9
    assert "top_k" not in wire and "min_p" not in wire
    assert wire["reasoning_effort"] == "xhigh"
    assert wire["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "xhigh"}


def test_thinking_off_sampling_reaches_actual_wire():
    requests = []
    def send(request):
        requests.append(json.loads(request.content)); return completion()
    model = client_for(send)
    try:
        model.generate_json(contents=["test"], system_instruction="JSON", response_schema=FINAL,
            max_output_tokens=4096, temperature=.2, top_p=.9, enable_thinking=False, reasoning_effort=None)
    finally: model.client.close()
    wire = requests[0]
    assert wire["max_completion_tokens"] == 4096
    assert wire["temperature"] == .2 and wire["top_p"] == .9
    assert "reasoning_effort" not in wire
    assert wire["chat_template_kwargs"] == {"enable_thinking": False}


def test_real_client_has_one_hour_timeout_and_no_sdk_retries():
    model = GPTModel(api_key="unit-test-not-a-credential", model="qwen3.8-27b")
    try:
        assert model.client.timeout.read == REQUEST_TIMEOUT_SECONDS
        assert model.client.timeout.write == REQUEST_TIMEOUT_SECONDS
        assert model.client.max_retries == 0
    finally:
        model.client.close()


def test_rejected_schema_never_downgrades_or_retries_json_mode():
    sent, records = [], []
    def send(request):
        sent.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "unsupported schema", "type": "invalid_request_error"}})
    model = client_for(send)
    try:
        with pytest.raises(BadRequestError):
            model.generate_json(contents=[], system_instruction="JSON", response_schema=FINAL,
                                retry_empty_length=True, attempt_observer=records.append)
    finally: model.client.close()
    assert len(sent) == 1 and sent[0]["response_format"]["type"] == "json_schema"
    assert records[-1]["status"] == "api_error"


def test_empty_length_retry_preserves_exact_serialized_schema_request():
    sent, records = [], []
    def send(request):
        sent.append(request.content)
        return completion("", "length") if len(sent) == 1 else completion()
    model = client_for(send)
    try:
        model.generate_json(contents=[], system_instruction="JSON", response_schema=FINAL,
            retry_empty_length=True, enable_thinking=True, reasoning_effort="medium", attempt_observer=records.append)
    finally: model.client.close()
    assert len(sent) == 2 and sent[0] == sent[1]
    assert json.loads(sent[1])["response_format"]["json_schema"]["schema"] == FINAL


def test_attempt_record_keeps_request_text_without_image_data(tmp_path):
    image = tmp_path / "view.png"; image.write_bytes(b"\x89PNG\r\n\x1a\nframe")
    requests, records = [], []
    def send(request):
        requests.append(json.loads(request.content)); return completion()
    model = client_for(send)
    try:
        model.generate_json(contents=["[CURRENT VIEW]", image, "prompt"], system_instruction="JSON",
                            response_schema=FINAL, attempt_observer=records.append)
    finally: model.client.close()
    assert [part["type"] for part in requests[0]["messages"][1]["content"]] == ["text", "image_url", "text"]
    assert records[0]["request"]["messages"][1]["content"] == [
        {"type": "text", "text": "[CURRENT VIEW]"}, {"type": "text", "text": "prompt"}]
    assert records[0]["request"]["response_format"] == requests[0]["response_format"]
