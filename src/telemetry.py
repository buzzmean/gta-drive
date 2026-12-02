import json
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from time import monotonic


class TickLog:
    """One writer; filesystem latency does not block the input watchdog."""
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")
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
            self.file.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            self.file.flush()

    def __exit__(self, *exc):
        self.queue.put(None)
        self.writer.join()
        self.file.close()
