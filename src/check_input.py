"""Probe virtual analog output with neutral values only; no hooks/game input."""
from .game_input import open_gamepad


def main():
    try:
        controller = open_gamepad(required=True)
    except RuntimeError as exc:
        print(str(exc), flush=True)
        return 2
    controller.write(0., 0., 0.)
    print("Virtual analog device ready (neutral axes). Game bindings still need a live check.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
