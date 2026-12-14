#!/usr/bin/env python3
"""Per-platform step ledger for pre-filing verification, deduplication and crash-safe issue filing."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile

from failure_issues import gh
from tlx_ops_bench_dashboard import ARCHIVE_TAG, REPO, ensure_archive_release, sh
from tlx_ops_bench_regressions import MARKER, episode, issue_body, issue_title

LEDGER_SCHEMA = 1
DEFAULT_BUDGET = 6
DEFAULT_MAX_RETRIES = 1
DEFAULT_ESCALATION_NIGHTS = 5


def ledger_name(platform):
    return f"ledger.{platform}.json"


def empty_ledger(platform):
    return {"schema": LEDGER_SCHEMA, "platform": platform, "steps": {}}


def load_ledger(path, platform):
    p = Path(path)
    if not p.exists():
        return empty_ledger(platform)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("steps"), dict):
        raise ValueError(f"Invalid ledger in {path}")
    data.setdefault("schema", LEDGER_SCHEMA)
    data.setdefault("platform", platform)
    return data


def save_ledger(path, ledger):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def download_release_ledger(platform, dest):
    release = ensure_archive_release()
    name = ledger_name(platform)
    if any(a["name"] == name for a in release.get("assets", [])):
        with tempfile.TemporaryDirectory() as tmp:
            sh("gh", "release", "download", ARCHIVE_TAG, "--repo", REPO, "--pattern", name, "--dir", tmp)
            Path(dest).write_text(Path(tmp, name).read_text(encoding="utf-8"), encoding="utf-8")
    return load_ledger(dest, platform)


def upload_release_ledger(platform, path):
    ensure_archive_release()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / ledger_name(platform)
        target.write_text(Path(path).read_text(encoding="utf-8"), encoding="utf-8")
        sh("gh", "release", "upload", ARCHIVE_TAG, str(target), "--repo", REPO, "--clobber")


def _single_case_alert(alert, case, step_id):
    return {
        "platform": alert["platform"],
        "op": alert["op"],
        "direction": alert["direction"],
        "date": alert["date"],
        "sha": alert["sha"],
        "reasons": list(alert.get("reasons", [])),
        "median_ratio": case["ratio"],
        "compared": alert.get("compared", 1),
        "reported_cases": alert.get("reported_cases", 1),
        "space": alert.get("space"),
        "required_ratio": case.get("required_ratio", alert.get("required_ratio")),
        "confirmation_date": alert.get("confirmation_date"),
        "environment": copy.deepcopy(alert.get("environment", {})),
        "detectors": [case.get("detector", "recent")],
        "evidence": {
            case.get("detector", "recent"):
            copy.deepcopy((alert.get("evidence") or {}).get(
                case.get("detector", "recent"),
                {
                    "reasons": list(alert.get("reasons", [])),
                    "median_ratio": case["ratio"],
                    "compared": alert.get("compared", 1),
                    "confirmation_date": alert.get("confirmation_date"),
                },
            ))
        },
        "cases": [copy.deepcopy(case)],
        "episodes": [step_id],
    }


def _step_spec(alert, case, step_id):
    return {
        "step_id": step_id,
        "op": alert["op"],
        "direction": alert["direction"],
        "key": case["key"],
        "platform": alert["platform"],
        "good_sha": case["good_sha"],
        "bad_sha": alert["sha"],
        "good_date": case.get("good_date"),
        "bad_date": alert["date"],
        "required_ratio": case.get("required_ratio", alert["required_ratio"]),
        "space": alert.get("space"),
        "verify_only": True,
    }


def _marker_index(issues):
    seen = {}
    for issue in issues or ():
        if "pull_request" in issue:
            continue
        for marker in MARKER.findall(issue.get("body") or ""):
            seen.setdefault(marker, issue["number"])
    return seen


def ingest(ledger, alerts, *, budget=DEFAULT_BUDGET, max_retries=DEFAULT_MAX_RETRIES, existing_issues=None):
    """Add per-case steps without blocking batches by title, and admit up to `budget` steps for GPU verification."""
    steps = ledger["steps"]
    seen_markers = _marker_index(existing_issues)
    for alert in alerts:
        if alert["platform"] != ledger["platform"]:
            continue
        for case in alert["cases"]:
            step_id = episode(alert, case)
            prefix = step_id.rsplit("|", 1)[0]
            onset = step_id.rsplit("|", 1)[1]
            entry = steps.get(step_id)
            if entry is None:
                entry = {
                    "step_id": step_id,
                    "prefix": prefix,
                    "platform": alert["platform"],
                    "op": alert["op"],
                    "direction": alert["direction"],
                    "case_key": case["key"],
                    "onset": onset,
                    "spec": _step_spec(alert, case, step_id),
                    "alert": _single_case_alert(alert, case, step_id),
                    "status": "pending",
                    "attempt": 0,
                    "retries": 0,
                    "low_dates": [],
                    "first_seen": alert["date"],
                    "last_seen": alert["date"],
                    "verification": None,
                    "issue_number": None,
                    "issue_kind": None,
                }
                steps[step_id] = entry
            if alert["date"] not in entry["low_dates"]:
                entry["low_dates"] = sorted(entry["low_dates"] + [alert["date"]])
            if alert["date"] > entry["last_seen"]:
                entry["last_seen"] = alert["date"]
            if entry["issue_number"] is None and step_id in seen_markers:
                entry["issue_number"] = seen_markers[step_id]
                entry["status"] = "filed"

    eligible = [
        entry for entry in steps.values()
        if entry["status"] == "pending" or (entry["status"] == "inconclusive" and entry["retries"] < max_retries)
    ]
    eligible.sort(key=lambda e: (e["first_seen"], e["op"], e["direction"], e["case_key"], e["step_id"]))

    dispatched = []
    for entry in eligible[:max(0, budget)]:
        if entry["status"] == "inconclusive":
            entry["retries"] += 1
        entry["attempt"] += 1
        entry["status"] = "queued"
        dispatched.append({**copy.deepcopy(entry["spec"]), "attempt": entry["attempt"]})
    return ledger, dispatched


def record_verification(ledger, step_id, attempt, result):
    """Accept a verification outcome only for the current queued attempt; reject stale workers."""
    entry = ledger["steps"].get(step_id)
    if entry is None or entry["status"] != "queued" or entry["attempt"] != attempt:
        return False
    status = result.get("status")
    if status not in ("reproduced", "not_reproduced", "inconclusive"):
        raise ValueError(f"Unsupported verification status: {status!r}")
    entry["status"] = status
    entry["verification"] = copy.deepcopy(result)
    return True


def _format_verification_block(entry):
    v = entry.get("verification") or {}
    lines = ["", "## Same-GPU verification", ""]
    if entry["status"] == "reproduced":
        good = v.get("good_tflops")
        bad = v.get("bad_tflops")
        ratio = v.get("ratio")
        req = v.get("required_ratio")
        loss = f"{(1 - ratio) * 100:.1f}%" if isinstance(ratio, (int, float)) else "not available"
        lines.append(f"Reproduced on one GPU (`{entry['case_key']}`): good `{good:.2f}` vs bad `{bad:.2f}` TFLOP/s "
                     f"(loss {loss}, required ratio <= {req:.4f})." if isinstance(good, (
                         int, float)) and isinstance(bad, (int, float)) and isinstance(req, (
                             int, float)) else f"Reproduced on one GPU (`{entry['case_key']}`).")
        if v.get("run_url"):
            lines.append(f"[Verification run and evidence]({v['run_url']}).")
        if v.get("ir_brief"):
            lines.extend(
                ["", v["ir_brief"], "", "Endpoint IR diff covers the full range and is not a first-bad commit."])
    else:
        reason = v.get("reason") or ("awaiting GPU verification budget"
                                     if entry["status"] == "pending" else "inconclusive")
        lines.append(
            f"Unattributed persistent nightly drop across {len(entry['low_dates'])} night(s) "
            f"({entry['low_dates'][0]} to {entry['low_dates'][-1]}). Verification status: `{entry['status']}` ({reason})."
        )
        if v.get("run_url"):
            lines.append(f"[Latest verification attempt]({v['run_url']}).")
    return "\n".join(lines)


def _issue_body_with_verification(entry, repo, run_url, commit_dates):
    base = issue_body(entry["alert"], repo, run_url, commit_dates)
    marker_line = f"<!-- tlx-perf-episode: {entry['step_id']} -->"
    block = _format_verification_block(entry)
    if marker_line in base:
        before, _, after = base.rpartition(marker_line)
        return before.rstrip() + "\n" + block + "\n\n" + marker_line + after
    return base + "\n" + block + "\n\n" + marker_line


def reconcile_and_file(ledger, repo, run_url, api=gh, *, escalation_nights=DEFAULT_ESCALATION_NIGHTS):
    """Reconcile against existing episode markers first, then file reproduced or persistently-low unattributed steps."""
    candidates = [
        entry for entry in ledger["steps"].values()
        if entry["issue_number"] is None and (entry["status"] == "reproduced" or (
            entry["status"] in ("inconclusive", "pending") and len(entry["low_dates"]) >= escalation_nights))
    ]
    if not candidates:
        return []
    labelled = api("GET", f"repos/{repo}/issues?state=all&labels=perf-regression&per_page=100", paginate=True)
    seen = _marker_index(labelled)
    filed = []
    for entry in sorted(candidates, key=lambda e: (e["first_seen"], e["step_id"])):
        step_id = entry["step_id"]
        if step_id in seen:
            entry["issue_number"] = seen[step_id]
            entry["issue_kind"] = entry["issue_kind"] or ("perf-regression"
                                                          if entry["status"] == "reproduced" else "unattributed")
            entry["status"] = "filed"
            continue
        spec = entry["spec"]
        commit_dates = {
            sha: api("GET", f"repos/{repo}/commits/{sha}")["commit"]["committer"]["date"]
            for sha in (spec["good_sha"], spec["bad_sha"])
        }
        kind = "perf-regression" if entry["status"] == "reproduced" else "unattributed"
        body = _issue_body_with_verification(entry, repo, run_url, commit_dates)
        title = issue_title(entry["alert"])
        if kind == "unattributed":
            title = f"{title} ({entry['case_key'].rsplit('/', 1)[-1]})"
        issue = api("POST", f"repos/{repo}/issues",
                    {"title": title, "body": body, "labels": ["nightly", "perf-regression"]})
        entry["issue_number"] = issue["number"]
        entry["issue_kind"] = kind
        entry["status"] = "filed"
        seen[step_id] = issue["number"]
        filed.append({"step_id": step_id, "issue_number": issue["number"], "kind": kind, "url": issue["html_url"]})
    return filed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest")
    ing.add_argument("--ledger", required=True)
    ing.add_argument("--platform", required=True)
    ing.add_argument("--regressions", required=True)
    ing.add_argument("--out-specs", required=True)
    ing.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ing.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ing.add_argument("--from-release", action="store_true")
    ing.add_argument("--to-release", action="store_true")
    ing.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", REPO))

    rec = sub.add_parser("reconcile-file")
    rec.add_argument("--ledger", required=True)
    rec.add_argument("--platform", required=True)
    rec.add_argument("--run-url", required=True)
    rec.add_argument("--out-filed", required=True)
    rec.add_argument("--escalation-nights", type=int, default=DEFAULT_ESCALATION_NIGHTS)
    rec.add_argument("--from-release", action="store_true")
    rec.add_argument("--to-release", action="store_true")
    rec.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", REPO))

    args = parser.parse_args()
    if args.cmd == "ingest":
        ledger = (download_release_ledger(args.platform, args.ledger) if args.from_release else load_ledger(
            args.ledger, args.platform))
        alerts = json.loads(Path(args.regressions).read_text(encoding="utf-8"))
        existing = gh("GET", f"repos/{args.repo}/issues?state=all&labels=perf-regression&per_page=100",
                      paginate=True) if args.from_release else None
        ledger, specs = ingest(ledger, alerts, budget=args.budget, max_retries=args.max_retries,
                               existing_issues=existing)
        save_ledger(args.ledger, ledger)
        if args.to_release:
            upload_release_ledger(args.platform, args.ledger)
        Path(args.out_specs).write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
        print(f"{args.platform}: dispatched {len(specs)} step(s)")
    else:
        ledger = (download_release_ledger(args.platform, args.ledger) if args.from_release else load_ledger(
            args.ledger, args.platform))
        filed = reconcile_and_file(ledger, args.repo, args.run_url, escalation_nights=args.escalation_nights)
        save_ledger(args.ledger, ledger)
        if args.to_release:
            upload_release_ledger(args.platform, args.ledger)
        Path(args.out_filed).write_text(json.dumps(filed, indent=2) + "\n", encoding="utf-8")
        print(f"{args.platform}: filed {len(filed)} issue(s)")


if __name__ == "__main__":
    main()
