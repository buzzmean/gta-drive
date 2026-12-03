"""Mirror the live driver's console, including startup errors and thread output."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import sys
from threading import RLock
import traceback


class Tee:
    def __init__(self, console, log, lock):
        self.console, self.log, self.lock = console, log, lock

    def write(self, text):
        with self.lock:
            self.log.write(text)
            self.log.flush()
            self.console.write(text)
            self.console.flush()
        return len(text)

    def flush(self):
        with self.lock:
            self.console.flush()
            self.log.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def run_logged(run, desktop=None):
    directory = (desktop or Path.home() / "Desktop") / "gta-drive-logs"
    directory.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
    index = 0
    while True:
        suffix = f"_{index}" if index else ""
        path = directory / f"{name}{suffix}.txt"
        try:
            stream = path.open("x", encoding="utf-8")
            break
        except FileExistsError:
            index += 1
    lock = RLock()
    with stream, redirect_stdout(Tee(sys.stdout, stream, lock)), redirect_stderr(Tee(sys.stderr, stream, lock)):
        print(f"Console log: {path}")
        try:
            run()
        except KeyboardInterrupt:
            print("Interrupted (Ctrl+C)", file=sys.stderr)
            return 130
        except Exception:
            traceback.print_exc()
            return 1
    return 0
