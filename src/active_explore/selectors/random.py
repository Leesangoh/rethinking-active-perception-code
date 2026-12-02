"""Uniform native actions with an episode-local, question-keyed RNG."""
import random
import time

from .base import Decision, Selector


class RandomSelector(Selector):
    name = "random"

    def reset(self, episode):
        self.rng = random.Random(episode["seed"])

    def select(self, ctx):
        started = time.monotonic()
        action = self.rng.choice(ctx.actions)
        return Decision(action, cost={"candidate_renders": 0, "scoring_calls": 0,
                                      "seconds": time.monotonic() - started})
