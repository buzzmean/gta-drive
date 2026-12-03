import sys

from src.run_console import run_logged


def test_desktop_log_flushes_stdout_stderr_and_traceback(tmp_path, capsys):
    def run():
        print("state=CALIBRATE", end="")
        print("test stderr", file=sys.stderr)
        path, = (tmp_path / "gta-drive-logs").glob("run_*.txt")
        contents = path.read_text(encoding="utf-8")
        assert str(path) in contents and "state=CALIBRATE" in contents and "test stderr" in contents
        raise RuntimeError("test failure")

    assert run_logged(run, tmp_path) == 1
    path, = (tmp_path / "gta-drive-logs").glob("*.txt")
    assert "RuntimeError: test failure" in path.read_text(encoding="utf-8")
    out, err = capsys.readouterr()
    assert "state=CALIBRATE" in out and "RuntimeError: test failure" in err
    assert run_logged(lambda: None, tmp_path) == 0
    assert len(list(path.parent.glob("*.txt"))) == 2
