"""Howdy framing popup — RGB + IR overlay with YuNet face landmarks."""

from __future__ import annotations

import argparse
import sys

from howdy_popup.paths import DEFAULT_SECS
from howdy_popup.preview import cmd_arm, cmd_frame, cmd_run, cmd_stop


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="howdy-popup")
    sub = parser.add_subparsers(dest="cmd", required=True)

    arm = sub.add_parser("arm", help="Arm preview for Howdy auth")
    arm.add_argument("--secs", type=int, default=DEFAULT_SECS)

    sub.add_parser("frame", help="Print PNG path for hyprlock reload_cmd")
    sub.add_parser("stop", help="Stop preview (after Howdy succeeds)")

    run = sub.add_parser("run", help="Run preview loop until epoch")
    run.add_argument("--until", type=int, required=True)
    run.add_argument("--no-window", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "arm":
        raise SystemExit(cmd_arm(args.secs))
    if args.cmd == "frame":
        raise SystemExit(cmd_frame())
    if args.cmd == "stop":
        raise SystemExit(cmd_stop())
    if args.cmd == "run":
        raise SystemExit(cmd_run(args.until, args.no_window))
    parser.error(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
