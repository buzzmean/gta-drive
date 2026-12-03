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


def save_camera_context(directory, frames, reason):
    """Bounded replay evidence, written only after input has been paused."""
    import cv2
    directory = Path(directory)
    try:
        directory.mkdir(parents=True,exist_ok=True)
        manifest = directory/"index.json"
        manifest.unlink(missing_ok=True)
        rows = []
        for i,(frame,observations) in enumerate(list(frames)[-32:]):
            name = f"{i:02d}.jpg"
            if not cv2.imwrite(str(directory/name),frame,[cv2.IMWRITE_JPEG_QUALITY,95]):
                raise OSError("Could not save camera replay frame")
            rows.append(dict(observations,file=name))
        data = dict(reason=reason,frames=rows)
        temporary = directory/"index.json.tmp"
        temporary.write_text(json.dumps(json_value(data),ensure_ascii=False,allow_nan=False),encoding="utf-8")
        temporary.replace(manifest)
        return str(manifest)
    except (OSError,cv2.error,ValueError) as exc:
        print(f"Camera diagnostic context failed: {exc}",flush=True)
        return None


class TickLog:
    """One writer; filesystem latency does not block the input watchdog."""
    def __init__(self, path, max_bytes=30*1024*1024, backups=4):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(path)
        self.max_bytes, self.backups = max_bytes, backups
        self.file = self.path.open("ab")
        self.queue = SimpleQueue()
        self.writer = Thread(target=self.write, daemon=True)

    def __enter__(self):
        self.writer.start()
        return self

    def emit(self, sample, event, **fields):
        now = monotonic()
        if sample.frame_id or event == "paused":
            self.queue.put(dict(frame_id=sample.frame_id, monotonic_s=now, event=event,
                                frame_age_ms=(now-sample.captured)*1000,
                                model_age_ms=(now-sample.model_time)*1000, **fields))

    def record(self, event, **fields):
        """Frame-independent events, including manual activation before frame 1."""
        self.queue.put(dict(monotonic_s=monotonic(), event=event, **fields))

    def write(self):
        for row in iter(self.queue.get, None):
            try:
                line = json.dumps(json_value(row), ensure_ascii=False, allow_nan=False)
            except Exception as exc:
                # Cyclic containers or broken custom mapping methods affect only this tick.
                line = json.dumps({"event": "serialization_error", "error": type(exc).__name__})
            data = (line+"\n").encode("utf-8")
            if len(data) > self.max_bytes:
                data = b'{"event":"oversized_tick"}\n'
            if self.file.tell() and self.file.tell()+len(data) > self.max_bytes:
                self.file.close()
                for index in range(self.backups, 0, -1):
                    source = self.path if index == 1 else self.path.with_name(f"{self.path.name}.{index-1}")
                    if source.exists():
                        source.replace(self.path.with_name(f"{self.path.name}.{index}"))
                self.file = self.path.open("ab")
            self.file.write(data)
            self.file.flush()

    def __exit__(self, *exc):
        self.queue.put(None)
        self.writer.join()
        self.file.close()
