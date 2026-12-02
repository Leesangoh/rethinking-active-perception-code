"""SDK wire tests with MockTransport only; no endpoint calls."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import selector_runtime
from esi_selectors.reader import ReaderClient
from models.gpt import GPTModel, REQUEST_TIMEOUT_SECONDS


def response(tokens=None, content="A"):
    choice = {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
    if tokens is not None:
        entries = [{"token": token, "logprob": value, "bytes": list(token.encode())} for token, value in tokens]
        choice["logprobs"] = {"content": [{**entries[0], "top_logprobs": entries}]}
    return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0,
                                    "model": "qwen3.8-27b", "choices": [choice]})


class ReaderTests(unittest.TestCase):
    def client(self, tokens):
        requests = []
        def send(request):
            requests.append(json.loads(request.content))
            return response(tokens)
        client = OpenAI(api_key="unit-test", base_url="http://unit.test/v1", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(send)))
        self.addCleanup(client.close)
        return ReaderClient(client=client), requests

    def test_option_probabilities_sum_token_variants_and_normalize(self):
        reader, requests = self.client([(" A", math.log(.2)), ("A", math.log(.1)),
                                        ("B", math.log(.3)), ("C", math.log(.4))])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(b"image")
            for probability in reader.option_distribution([path], "Question?", ["yes", "no"]):
                self.assertAlmostEqual(probability, .5)
        wire = requests[0]
        self.assertEqual(wire["model"], "qwen3.8-27b")
        self.assertEqual(wire["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(wire["max_completion_tokens"], 1)
        self.assertTrue(wire["logprobs"])
        self.assertEqual(wire["top_logprobs"], 20)
        self.assertNotIn("reasoning_effort", wire)
        self.assertNotIn("response_format", wire)
        self.assertEqual(wire["messages"][1]["content"][1]["text"], "Question?\n\nA: yes\nB: no")
        self.assertTrue(wire["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_yes_probability_and_lsv_letters_use_logprobs(self):
        reader, _ = self.client([(" Yes", math.log(.3)), ("No", math.log(.7))])
        self.assertAlmostEqual(reader.yes_probability([], "Worth exploring?"), .3)
        reader, _ = self.client([("B", -1000), ("C", -1001)])
        values = reader.choose_letter([], "Pick a direction", ["A", "B", "C"])
        self.assertEqual(values[0], 0)
        self.assertAlmostEqual(sum(values), 1)
        self.assertGreater(values[1], values[2])

    def test_27_navigation_options_use_distinct_single_letter_labels(self):
        reader, requests = self.client([("A", math.log(.2)), (" a", math.log(.8))])
        probabilities = reader.option_distribution([], "Path?", [str(i) for i in range(27)])
        self.assertEqual(len(probabilities), 27)
        self.assertAlmostEqual(probabilities[0], .2)
        self.assertAlmostEqual(probabilities[26], .8)
        self.assertIn("a: 26", requests[0]["messages"][1]["content"][0]["text"])

    def test_missing_logprobs_or_labels_fail_instead_of_inventing_belief(self):
        for tokens in (None, [("?", -1)]):
            reader, _ = self.client(tokens)
            with self.assertRaises(ValueError):
                reader.option_distribution([], "Q", ["one", "two"])

    def test_endpoint_comes_from_openai_base_url_and_wire_bytes_do_not_depend_on_it(self):
        requests, urls = [], []
        def send(request):
            requests.append(request.content)
            urls.append(str(request.url))
            return response(content='{"action":"stop","answer":"yes"}')
        for base_url in ("http://first.test/v1", "http://second.test/v1"):
            with patch.dict(os.environ, {"OPENAI_BASE_URL": base_url}, clear=True):
                model = GPTModel(api_key="unit-test", model="qwen3.8-27b")
            self.assertEqual(model.client.max_retries, 0)
            self.assertEqual(model.client.timeout.read, REQUEST_TIMEOUT_SECONDS)
            url = str(model.client.base_url)
            self.assertEqual(url, base_url + "/")
            model.client.close()
            model.client = OpenAI(api_key="unit-test", base_url=url, max_retries=0,
                                  http_client=httpx.Client(transport=httpx.MockTransport(send)))
            self.addCleanup(model.client.close)
            model.generate_json(contents=["frozen prompt"], system_instruction="JSON", response_schema={"type": "object"},
                                max_output_tokens=40960, temperature=.2, top_p=.9,
                                enable_thinking=True, reasoning_effort="xhigh")
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(urls, ["http://first.test/v1/chat/completions", "http://second.test/v1/chat/completions"])

    def test_reader_uses_the_main_loop_client_configuration(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://reader.test/v1"}, clear=True):
            reader = ReaderClient(api_key="unit-test")
        self.addCleanup(reader.client.close)
        self.assertEqual(str(reader.client.base_url), "http://reader.test/v1/")
        self.assertEqual(reader.client.max_retries, 0)
        self.assertEqual(reader.client.timeout.read, REQUEST_TIMEOUT_SECONDS)


if __name__ == "__main__":
    unittest.main()
