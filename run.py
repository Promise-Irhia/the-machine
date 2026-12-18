#!/usr/bin/env python3
"""Chat with THE MACHINE.

    python run.py            type to it (use /voice any time to start talking)
    python run.py --voice    start in voice mode right away
    python run.py --listen   always listening; wakes when a sentence starts with a name ("Guardian, ...")
    python run.py --wake     wait quietly for "hey jarvis", then listen
"""
import argparse
import sys

from machine.app import build_app


def main() -> None:
    parser = argparse.ArgumentParser(description="THE MACHINE")
    parser.add_argument("--voice", action="store_true", help="start in voice mode")
    parser.add_argument("--listen", action="store_true", help="always listening; wakes on a personality's name")
    parser.add_argument("--wake", action="store_true", help="wait for the wake word, then listen")
    args = parser.parse_args()
    build_app().run(start_voice=args.voice, start_wake=args.wake, start_listen=args.listen)


if __name__ == "__main__":
    sys.exit(main())
