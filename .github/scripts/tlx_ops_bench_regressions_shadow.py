#!/usr/bin/env python3
"""Replay episode tracking from local regressions.json and perf issue JSON. Never files or dispatches."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from tlx_ops_bench_regressions import MARKER, episode


def replay(alerts, issues):
    tracked = defaultdict(set)
    unmarked = 0
    for issue in issues:
        if "pull_request" in issue:
            continue
        markers = MARKER.findall(issue.get("body") or "")
        if not markers:
            unmarked += 1
        for marker in markers:
            tracked[marker].add(issue["number"])

    episodes = {}
    for alert in alerts:
        for case in alert["cases"]:
            key = episode(alert, case)
            if key not in episodes:
                episodes[key] = {
                    "episode": key,
                    "case_key": case["key"],
                    "tracked_by": sorted(tracked.get(key, ())),
                    "observations": [],
                }
            episodes[key]["observations"].append({
                "date": alert["date"],
                "sha": alert["sha"],
                "environment": alert["environment"],
                "case": case,
            })
    return {
        "comparability": "not_evaluated",
        "issues_without_episode_markers": unmarked,
        "episodes": list(episodes.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regressions", type=Path, help="Archived regressions.json")
    parser.add_argument("issues", type=Path, help="Saved JSON array of perf-regression issues, including closed issues")
    args = parser.parse_args()
    alerts = json.loads(args.regressions.read_text(encoding="utf-8"))
    issues = json.loads(args.issues.read_text(encoding="utf-8"))
    print(json.dumps(replay(alerts, issues), indent=2))


if __name__ == "__main__":
    main()
