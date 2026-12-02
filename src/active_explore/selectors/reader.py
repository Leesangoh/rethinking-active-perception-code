"""Frozen Qwen option-token reader. Constructing it never contacts the endpoint."""
import math
import string

from .base import ReaderClient as ReaderInterface


class ReaderClient(ReaderInterface):
    def __init__(self, api_key=None, client=None):
        from models.gpt import GPTModel

        # Same SDK client configuration as the main loop: endpoint from
        # OPENAI_BASE_URL, one-hour timeout, no SDK retries. CPU tests inject
        # a client instead.
        if client is None:
            client = GPTModel(api_key=api_key, model="qwen3.8-27b").client
        self.client = client

    def _distribution(self, images, prompt, tokens, case_sensitive=True):
        from models.gpt import image_url_part

        if not tokens or len(set(tokens)) != len(tokens):
            raise ValueError("reader requires distinct single-token labels")
        response = self.client.chat.completions.create(
            model="qwen3.8-27b",
            messages=[
                {"role": "system", "content": "Labels are case-sensitive. Answer using exactly one label and no other text: "
                 + ", ".join(tokens)},
                {"role": "user", "content": [*[image_url_part(path) for path in images],
                                              {"type": "text", "text": prompt}]},
            ],
            max_completion_tokens=1, temperature=0.0, top_p=1.0,
            logprobs=True, top_logprobs=20,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        choice = response.choices[0]
        content = getattr(getattr(choice, "logprobs", None), "content", None)
        if not content:
            raise ValueError("reader endpoint did not return option-token logprobs")
        first = content[0]
        candidates = {item.token: item.logprob for item in (first.top_logprobs or [])}
        candidates.setdefault(first.token, first.logprob)
        grouped = {token: [] for token in tokens}
        for token, logprob in candidates.items():
            normalized = token.strip() if case_sensitive else token.strip().casefold()
            for label in tokens:
                expected = label if case_sensitive else label.casefold()
                if normalized == expected and math.isfinite(logprob) and logprob > -9999:
                    grouped[label].append(logprob)
        # Missing labels in top-20 have zero observed mass. Never manufacture a
        # uniform belief or parse a generated answer when the server omits all.
        present = [value for values in grouped.values() for value in values]
        if not present:
            raise ValueError("reader returned no requested option tokens in top_logprobs")
        offset = max(present)
        weights = [sum(math.exp(value - offset) for value in grouped[label]) for label in tokens]
        return [weight / sum(weights) for weight in weights]

    def option_distribution(self, images, question, options):
        # Long-term navigation has up to 27 complete path options. Lowercase
        # labels extend the single-letter alphabet without multi-token 'AA'.
        alphabet = string.ascii_uppercase + string.ascii_lowercase
        if not options or len(options) > len(alphabet):
            raise ValueError("option reader requires 1..52 options")
        letters = list(alphabet[:len(options)])
        prompt = question + "\n\n" + "\n".join(f"{letter}: {option}" for letter, option in zip(letters, options))
        return self.choose_letter(images, prompt, letters)

    def yes_probability(self, images, prompt):
        return self._distribution(images, prompt + "\nAnswer Yes or No.", ["Yes", "No"], case_sensitive=False)[0]

    def choose_letter(self, images, prompt, letters):
        if any(len(letter) != 1 or letter not in string.ascii_letters for letter in letters):
            raise ValueError("choose_letter requires single ASCII letters")
        return self._distribution(images, prompt, letters)
