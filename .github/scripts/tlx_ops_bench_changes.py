"""Replay TLX throughput changes. Only the regression policy can file issues."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import geometric_mean

import tlx_ops_bench_dashboard as dashboard
from tlx_ops_bench_dashboard import change_kind, comparable, reliable, valid
from tlx_ops_bench_regressions import environment


def evidence(ratio, followup, clean):
    kind = change_kind(ratio)
    if not kind:
        state = "below_threshold"
    elif not clean:
        state = "uncertain"
    elif followup is None:
        state = "pending"
    elif change_kind(followup) == kind:
        state = "held"
    else:
        state = "transient"
    return {"change": kind, "ratio": ratio, "followup_ratio": followup, "state": state}


def cohorts(night):
    groups = defaultdict(dict)
    for op, result in night["ops"].items():
        for case in result["cases"]:
            if valid(case):
                groups[op, case["direction"]][case["key"]] = case
    return groups


def reference(case):
    value = case.get("ref_tflops")
    return None if isinstance(value, float) and not math.isfinite(value) else value


def compare(a, b, check):
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return None
    ratios = {k: b[k]["tlx_tflops"] / a[k]["tlx_tflops"] for k in keys}
    overall = geometric_mean(ratios.values())
    if not change_kind(overall) and not any(map(change_kind, ratios.values())):
        return None
    rows = []
    cohort_clean = True
    for key in keys:
        x, y = a[key], b[key]
        z = check.get(key) if check is not None else None
        clean = reliable(x) and reliable(y) and (check is None or z is not None and reliable(z))
        cohort_clean &= clean
        followup = z["tlx_tflops"] / x["tlx_tflops"] if z else None
        row = evidence(ratios[key], followup, clean)
        row.update(key=key, params=y["params"], dtype=y["dtype"], before=x["tlx_tflops"], after=y["tlx_tflops"],
                   status_before=x["status"], status_after=y["status"], status_followup=z["status"] if z else None,
                   reference_before=reference(x), reference_after=reference(y))
        rows.append(row)
    complete = all(row["followup_ratio"] is not None for row in rows)
    held_ratio = geometric_mean(row["followup_ratio"] for row in rows) if complete else None
    return {
        "cohort": evidence(overall, held_ratio, cohort_clean), "cases": rows, "dropped_keys":
        sorted(a.keys() - b.keys())
    }


def annotation_drafts(record):
    """An overnight move can just undo a spike. Draft only new episodes against the earlier healthy level."""
    for change, kind in (("lift", "improvement"), ("regression", "regression")):
        cases = [
            c for c in record["cases"] if c["change"] == change and c["state"] == "held" and c.get("episode_baseline")
        ]
        if not cases:
            continue
        draft = {k: record[k] for k in ("platform", "op", "direction", "date")}
        gain = geometric_mean(c["after"] / c["episode_baseline"] for c in cases) - 1
        draft.update(
            kind=kind, case_keys=[c["key"] for c in cases],
            title=f"{record['op']} {record['direction']} throughput {gain:+.2%}", detail=
            f"Geometric mean vs. the prior baseline for {len(cases)} of {len(record['cases'])} common inputs. Attribution pending."
        )
        yield draft


def changes(nights, date):
    """Report new moves and revisit the preceding step without shifting its baseline or commit range."""
    nights = sorted((n for n in nights if n["date"] <= date), key=lambda n: n["date"])
    if not nights or nights[-1]["date"] != date:
        raise ValueError(f"Missing summary for {date}")
    platform, = {n["platform"] for n in nights}
    confirmed = {}
    recoveries = set()
    for group in dashboard.episodes(nights):
        for row in group["rows"]:
            identity = group["op"], group["direction"], row["case"]
            if row["confirmed"] is not None:
                confirmed[group["start"], identity, group["kind"]] = row["baseline"]
            if row["recovered"] is not None:
                recoveries.add((row["recovered"], identity))
    records = []
    for i in range(max(1, len(nights) - 2), len(nights)):
        before, after = nights[i - 1:i + 1]
        check = nights[i + 1] if i + 1 < len(nights) else None
        followup = cohorts(check) if check else None
        a, b = cohorts(before), cohorts(after)
        found = dashboard.commits(before["sha"], after["sha"])
        for group in sorted(a.keys() & b.keys()):
            op, direction = group
            if not comparable(before, after, op):
                continue
            next_cases = None
            if check:
                next_cases = followup.get(group, {}) if comparable(after, check, op) else {}
            result = compare(a[group], b[group], next_cases)
            if not result:
                continue
            for case in result["cases"]:
                identity = op, direction, case["key"]
                case["episode_baseline"] = confirmed.get((i, identity, case["change"]))
                case["recovery"] = (i, identity) in recoveries
            result.update(
                platform=platform, op=op, direction=direction, space=after["ops"][op].get("space"), date=after["date"],
                sha=after["sha"], previous_date=before["date"], previous_sha=before["sha"],
                followup_date=check["date"] if check else None, followup_sha=check["sha"] if check else None,
                environment_before=environment(before), environment_after=environment(after),
                environment_changes=dashboard.env_changes(before, after),
                followup_changes=dashboard.env_changes(after, check) if check else [],
                candidates=dashboard.suspects(found, op, platform, signature=None) if found is not None else None)
            result["annotation_drafts"] = list(annotation_drafts(result))
            records.append(result)
    return records


def report(records):
    if not records:
        return
    print("#### TLX throughput changes\n")
    print(
        "Faster and slower count inputs that moved at least 10% since the previous run. "
        "Drafts require a sustained change against the historical baseline. See changes.json for unverified candidates.\n"
    )
    print("| First night | Op | Geomean | Common | Faster | Slower | Drafts | Dropped | Commits |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in records:
        a, b = r["previous_sha"], r["sha"]
        link = f"[{a[:9]}..{b[:9]}](https://github.com/{dashboard.REPO}/compare/{a}...{b})"
        moves = [c["change"] for c in r["cases"]]
        drafts = len(r["annotation_drafts"]) if r["followup_date"] else "pending"
        print(f"| {r['date']} | {r['op']} / {r['direction']} | {r['cohort']['ratio'] - 1:+.2%} | {len(moves)} | "
              f"{moves.count('lift')} | {moves.count('regression')} | {drafts} | {len(r['dropped_keys'])} | {link} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--platform", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records = changes(dashboard.read_summaries(args.directory)[args.platform], args.date)
    args.out.write_text(json.dumps(records, indent=2, allow_nan=False))
    report(records)
