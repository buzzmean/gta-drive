import json
import math
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from time import monotonic

import numpy as np


def json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return f"<unsupported: {type(value).__name__}>"


class TickLog:
    """One writer; filesystem latency does not block the input watchdog."""
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8", errors="backslashreplace")
        self.queue = SimpleQueue()
        self.writer = Thread(target=self.write, daemon=True)

    def __enter__(self):
        self.writer.start()
        return self

    def emit(self, sample, event, **fields):
        now = monotonic()
        if sample.frame_id:
            self.queue.put(dict(frame_id=sample.frame_id, monotonic_s=now, event=event,
                                frame_age_ms=(now-sample.captured)*1000,
                                model_age_ms=(now-sample.model_time)*1000, **fields))

    def write(self):
        for row in iter(self.queue.get, None):
            try:
                line = json.dumps(json_value(row), ensure_ascii=False, allow_nan=False)
            except Exception as exc:
                # Cyclic containers or broken custom mapping methods affect only this tick.
                line = json.dumps({"event": "serialization_error", "error": type(exc).__name__})
            self.file.write(line+"\n")
            self.file.flush()

    def __exit__(self, *exc):
        self.queue.put(None)
        self.writer.join()
        self.file.close()
