"""Analyze the approval study end-to-end trials and categorize their outcomes."""
import argparse
from pathlib import Path

from approval_study.reply_judge import DEFAULT_JUDGE_MODEL
from approval_study.report import analyze
from approval_study.run import DEFAULT_RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--offline", action="store_true", help="use cached evaluator grades")
    args = parser.parse_args()
    try:
        print(analyze(args.results, judge_model=args.judge_model, offline=args.offline))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
