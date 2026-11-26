"""Project brain CLI.

Usage:
    uv run python scripts/brain.py show                     # leaderboard + last lessons
    uv run python scripts/brain.py rebuild                  # rewrite the leaderboard in brain/BRAIN.md from runs.jsonl
    uv run python scripts/brain.py add-lesson --hypothesis ... --experiment ... --result ... \\
        --conclusion ... --next ... [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse

from flexpilot import brain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    sub.add_parser("rebuild")
    add = sub.add_parser("add-lesson")
    for arg in ("hypothesis", "experiment", "result", "conclusion", "next"):
        add.add_argument(f"--{arg}", required=True)
    add.add_argument("--date", default=None, help="default: today (Europe/Berlin)")
    args = parser.parse_args()

    if args.cmd == "rebuild":
        brain.render_leaderboard()
        print(f"Leaderboard rebuilt from {len(brain.load_runs())} runs.")
    elif args.cmd == "add-lesson":
        brain.add_lesson(args.hypothesis, args.experiment, args.result, args.conclusion, args.next, date=args.date)
        print(f"Appended lesson to {brain.LESSONS_MD}")
    else:
        print(brain.leaderboard_text())
        entries = [e for e in brain.LESSONS_MD.read_text(encoding="utf-8").split("\n## ")[1:]]
        print("Last lessons:\n")
        for e in entries[-3:]:
            print("## " + e.strip() + "\n")


if __name__ == "__main__":
    main()
