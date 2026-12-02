"""OpenAI-compatible chat client for the served VLM (vLLM endpoint).

The endpoint is read by the OpenAI SDK from OPENAI_BASE_URL, for example
http://localhost:8000/v1, and the key from OPENAI_API_KEY.
"""
from __future__ import annotations

import base64
import copy
import time
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI


REQUEST_TIMEOUT_SECONDS = 3600.0


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(raw_text or ""):
        if char not in "{[":
            continue
        try:
            parsed, _ = decoder.raw_decode(raw_text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0]
        if isinstance(parsed, dict):
            return parsed
    return None


def guess_mime_type(image_path: str | Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    return mime_type or "image/png"


def image_url_part(image_path: str | Path) -> dict[str, Any]:
    path = Path(image_path)
    with path.open("rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{guess_mime_type(path)};base64,{encoded}"},
    }


def response_format_for_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Wrap the caller's schema as a json_schema response format; JSON mode without a schema."""
    if schema is None:
        return {"type": "json_object"}
    return {"type": "json_schema", "json_schema": {
        "name": "decision", "schema": copy.deepcopy(schema),
    }}


class GPTModel:
    def __init__(self, api_key: str | None = None, model: str = "gpt-5"):
        key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("Missing OpenAI API key. Set OPENAI_API_KEY or pass api_key.")
        # XHIGH generations can exceed the SDK's default 600-second timeout, so
        # the timeout is set explicitly, with no hidden transport retries.
        self.client = OpenAI(api_key=key, timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS), max_retries=0)
        self.model = model

    def _convert_contents(self, contents: list[Any]) -> list[dict[str, Any]]:
        converted = []
        for item in contents:
            if isinstance(item, Path):
                converted.append(image_url_part(item))
            else:
                converted.append({"type": "text", "text": str(item)})
        return converted

    def generate_json(
        self,
        contents: list[Any],
        system_instruction: str,
        response_schema: dict[str, Any] | None = None,
        # Served reasoning models (e.g. Qwen via vLLM) spend their thinking
        # inside max_completion_tokens; a small budget can leave the content empty.
        max_output_tokens: int = 4096,
        temperature: float = 0.2,
        top_p: float = 0.9,
        # Optional sampling parameters, unset by default. `presence_penalty` is
        # an OpenAI field; top_k / min_p / repetition_penalty are vLLM
        # extensions and travel in extra_body.
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        # Thinking is off unless the caller enables it.
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        fallback: dict[str, Any] | None = None,
        retry_empty_length: bool = False,
        attempt_observer=None,
    ) -> tuple[dict[str, Any], str, str | None]:
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": self._convert_contents(contents)},
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": max_output_tokens,
            "response_format": response_format_for_schema(response_schema),
            # enable_thinking is always sent in chat_template_kwargs.
            "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        }
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
            kwargs["extra_body"]["chat_template_kwargs"]["reasoning_effort"] = reasoning_effort
        if presence_penalty is not None:
            kwargs["presence_penalty"] = presence_penalty
        for key, val in (("top_k", top_k), ("min_p", min_p),
                         ("repetition_penalty", repetition_penalty)):
            if val is not None:
                kwargs["extra_body"][key] = val
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        return self._generate_strict(kwargs, attempt_observer, retry_empty_length=retry_empty_length)

    def _generate_strict(self, kwargs, observer=None, retry_empty_length=True):
        """One same-payload retry on empty or length-cut output; no SDK retries.

        attempt_observer, if given, receives a record before and after every
        HTTP attempt. The record holds a copy of the request without the image
        parts.
        """
        client = self.client.with_options(max_retries=0)
        public_request = copy.deepcopy({**kwargs, "messages": [
            {**message, "content": [part for part in message["content"] if part.get("type") != "image_url"]}
            if isinstance(message.get("content"), list) else message
            for message in kwargs["messages"]]})
        for attempt in range(1, (2 if retry_empty_length else 1) + 1):
            started = time.monotonic()
            record = {"attempt": attempt, "request": public_request, "status": "started"}
            if observer:
                observer(copy.deepcopy(record))
            try:
                response = client.chat.completions.create(**copy.deepcopy(kwargs))
            except Exception as exc:
                record.update(status="api_error", error_type=type(exc).__name__,
                              wall_seconds=time.monotonic()-started)
                if observer:
                    observer(record)
                raise
            choice = response.choices[0]
            content = (choice.message.content or "").strip()
            thinking = str(getattr(choice.message, "reasoning", None)
                           or getattr(choice.message, "reasoning_content", None) or "").strip()
            if "<think>" in content:
                pre, _, rest = content.partition("<think>")
                body, closed, post = rest.partition("</think>")
                thinking = (thinking + "\n" + body).strip()
                content = (pre + post).strip() if closed else pre.strip()
            finish = getattr(choice, "finish_reason", None)
            usage = getattr(response, "usage", None)
            usage = usage.model_dump() if hasattr(usage, "model_dump") else None
            raw = f"<think>{thinking}</think>\n{content}" if thinking else content
            problem = "length" if finish == "length" else "empty" if not content else None
            record.update(status=problem or "completed", finish_reason=finish, raw_output=raw,
                          usage=usage, wall_seconds=time.monotonic()-started)
            if observer:
                observer(record)
            if problem:
                if attempt == 1 and retry_empty_length:
                    continue
                raise RuntimeError(f"generation failed after {attempt} attempts: {problem}; no settings changed")
            # Content without a JSON object is an error.
            parsed = extract_json_object(content)
            if not isinstance(parsed, dict):
                raise ValueError("strict generation returned invalid JSON; no repair call")
            return parsed, raw, finish
        raise AssertionError("unreachable")
