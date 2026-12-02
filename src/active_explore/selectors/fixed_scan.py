"""One full native yaw sweep, pitch up/down, then six translations; repeat."""
import math
import time

from .base import Decision, Selector


class FixedScanSelector(Selector):
    name = "fixed_scan"

    def reset(self, episode):
        turn_step = float(episode.get("turn_step", 15.0))
        if not math.isfinite(turn_step) or turn_step <= 0 or not math.isclose(360 / turn_step, round(360 / turn_step)):
            raise ValueError("fixed_scan requires a native turn step dividing 360 degrees")
        self.sequence = (["turn_right"] * round(360 / turn_step)
                         + ["turn_up", "turn_down", "move_forward", "move_right",
                            "move_backward", "move_left", "move_up", "move_down"])
        self.index = 0

    def select(self, ctx):
        started = time.monotonic()
        for _ in self.sequence:
            index = self.index
            action = self.sequence[index]
            self.index = (index + 1) % len(self.sequence)
            if action in ctx.actions:
                return Decision(action, cost={"candidate_renders": 0, "scoring_calls": 0,
                                              "seconds": time.monotonic() - started},
                                notes={"scan_index": index})
        raise ValueError("fixed_scan has no available camera primitive")
