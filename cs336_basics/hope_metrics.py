"""Publish the same step-indexed scalars saved by the training loop to Hope."""

import json
import math
import os
from pathlib import Path


class HopeMetrics:
    def __init__(self):
        if not os.environ.get("AFO_APPID"):
            raise RuntimeError("Hope Tracking requires the current worker's AFO_APPID")
        from hope import tracking

        self.tracking = tracking
        self.latest = {}

    def publish(self, step, values):
        for name, value in values.items():
            if value is None or not math.isfinite(value):
                continue
            if name in self.latest and step <= self.latest[name][0]:
                continue
            self.tracking.log_metric(name, value, step=step)
            self.latest[name] = (step, value)

    def replay(self, history: Path):
        with history.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    self.publish(row.pop("step"), row)

    def close(self):
        try:
            for name, (_, value) in self.latest.items():
                self.tracking.log_metric(name, value, indexable=True)
        finally:
            self.tracking.safe_close()
