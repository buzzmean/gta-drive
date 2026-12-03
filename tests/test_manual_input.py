import json
from types import SimpleNamespace

from src.manual_input import ManualInputMonitor
from src.telemetry import TickLog


def key(code, flags=0):
    return SimpleNamespace(vkCode=code, flags=flags)


def mouse(x=0, y=0, flags=0):
    return SimpleNamespace(pt=SimpleNamespace(x=x, y=y), flags=flags)


def test_physical_keys_are_separate_from_sendinput_and_typing():
    rows = []
    audit = ManualInputMonitor(lambda: True, rows.append, clock=lambda: 1.)
    for flags in (0x10, 0x02, 0x12):
        assert audit.keyboard_filter(0x100, key(0x57, flags)) is True
    audit.keyboard_filter(0x100, key(0x57))
    audit.keyboard_filter(0x100, key(0x57))  # Repeat.
    assert audit.snapshot()["keys"] == ["w"]
    audit.keyboard_filter(0x101, key(0x57))
    audit.keyboard_filter(0x100, key(0x42))  # Never capture arbitrary text.
    audit.poll()
    assert [(r["key"], r["action"]) for r in rows] == [("w", "down"), ("w", "up"), ("other", "down")]
    assert all(r["source"] == "physical" for r in rows)


def test_mouse_is_aggregated_and_injected_camera_motion_excluded():
    rows, clock = [], [0.]
    audit = ManualInputMonitor(lambda: True, rows.append, clock=lambda: clock[0])
    for flags in (1, 2, 3):
        audit.mouse_filter(0x200, mouse(999, 999, flags))
    audit.mouse_filter(0x200, mouse(10, 10))
    audit.mouse_filter(0x200, mouse(13, 8))
    assert audit.snapshot()["mouse_recent"]
    assert audit.poll() == []
    clock[0] = .25
    audit.poll()
    assert rows[0]["count"] == 2 and (rows[0]["dx"], rows[0]["dy"]) == (3, -2)
    audit.mouse_filter(0x201, mouse())
    audit.poll()
    assert rows[-1]["action"] == "left_down"


def test_no_global_keylogging_and_no_suppression_on_focus_loss():
    rows, focus = [], [True]
    audit = ManualInputMonitor(lambda: focus[0], rows.append)
    audit.keyboard_filter(0x100, key(0x57))
    audit.poll()
    focus[0] = False
    assert audit.keyboard_filter(0x100, key(0x41)) is True
    assert audit.mouse_filter(0x200, mouse()) is True
    audit.poll()
    assert len(rows) == 1 and audit.snapshot()["keys"] == []
    assert not audit.snapshot()["recent"]


def test_manual_events_flush_to_jsonl_even_before_first_frame(tmp_path):
    path = tmp_path/"ticks.jsonl"
    with TickLog(path) as log:
        audit = ManualInputMonitor(lambda: True, lambda row: log.record("manual_input", **row))
        audit.keyboard_filter(0x101, key(0x13))
        audit.mouse_filter(0x200, mouse())
        audit.__exit__()  # No OS listeners created in this unit test.
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2 and all(r["event"] == "manual_input" for r in rows)
    assert rows[0]["key"] == "pause"
