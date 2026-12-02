import json
from types import SimpleNamespace

import numpy as np

from src.telemetry import TickLog


def test_writer_normalizes_nested_values_and_survives_bad_rows(tmp_path):
    path = tmp_path / "ticks.jsonl"
    sample = SimpleNamespace(frame_id=42, captured=0., model_time=0.)
    cycle = []
    cycle.append(cycle)
    with TickLog(path) as log:
        log.emit(sample, "desired", values=[np.bool_(True), np.float32(1.5), np.int64(42)],
                 invalid={"numbers": (np.float32("nan"), np.float64("inf"), float("-inf")),
                          "other": object()})
        log.emit(sample, "bad_row", payload=cycle)
        log.emit(sample, "applied")
    first, bad, last = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    assert first["values"] == [True, 1.5, 42]
    assert list(map(type, first["values"])) == [bool, float, int]
    assert first["invalid"] == {"numbers": [None, None, None], "other": "<unsupported: object>"}
    assert bad["event"] == "serialization_error"
    assert last["event"] == "applied" and last["frame_id"] == 42
