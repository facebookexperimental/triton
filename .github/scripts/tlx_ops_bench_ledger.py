#!/usr/bin/env python3
"""Per-platform step ledger for pre-filing verification, deduplication and crash-safe issue filing."""
import argparse
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote

from failure_issues import gh
from tlx_ops_bench_dashboard import REPO, read_summaries
from tlx_ops_bench_regressions import (
    MARKER,
    STEP_RECURRING_RETURNS,
    day,
    episode,
    issue_body,
    issue_title,
    level,
    recurring_low_stats,
    regime,
    valid,
)

LEDGER_SCHEMA = 1
LEDGER_TAG = "tlx-ops-bench-state"
KEEP_REVISIONS = 50
MIN_PRUNE_AGE_MINUTES = 120
MAX_PLATFORM_ASSETS = 200
STALE_STARTER_MINUTES = 10
ASSET_IO_TIMEOUT_SECONDS = 60
DEFAULT_BUDGET = 6
DEFAULT_MAX_RETRIES = 1
DEFAULT_ESCALATION_NIGHTS = 5
DEFAULT_QUEUE_LEASE_HOURS = 30
DEFAULT_CLAIM_LEASE_MINUTES = 15


def _validate_platform(platform):
    if not isinstance(platform, str) or not re.fullmatch(r"[a-z0-9_-]+", platform):
        raise ValueError(f"Invalid platform name for release asset ledger: {platform!r}")
    return platform


def ledger_name(platform):
    return f"ledger.{_validate_platform(platform)}.json"


def ledger_revision_name(platform, rev):
    return f"ledger.{_validate_platform(platform)}.rev{rev:06d}.json"


def _ledger_revision(name, platform):
    m = re.fullmatch(rf"ledger\.{re.escape(_validate_platform(platform))}\.rev(\d+)\.json", name or "")
    return int(m.group(1)) if m else None


def empty_ledger(platform):
    return {
        "schema": LEDGER_SCHEMA, "platform": platform, "dispatch_seq": 0, "bucket_cursor": {}, "filing_claims": {},
        "pending_followups": {}, "acked_followups": [], "steps": {}
    }


def _normalize_ledger(data, platform):
    if not isinstance(data, dict) or not isinstance(data.get("steps"), dict):
        raise ValueError("Invalid ledger structure")
    data.setdefault("schema", LEDGER_SCHEMA)
    data.setdefault("platform", platform)
    data.setdefault("dispatch_seq", 0)
    data.setdefault("bucket_cursor", {})
    data.setdefault("filing_claims", {})
    data.setdefault("pending_followups", {})
    data.setdefault("acked_followups", [])
    return data


def load_ledger(path, platform):
    p = Path(path)
    if not p.exists():
        return empty_ledger(platform)
    return _normalize_ledger(json.loads(p.read_text(encoding="utf-8")), platform)


def save_ledger(path, ledger):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _http_status(exc):
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    text = f"{getattr(exc, 'stderr', '')} {exc}"
    m = re.search(r"\bHTTP\s+(\d{3})\b", text)
    return int(m.group(1)) if m else None


def _download_release_asset(repo, asset_id, *, timeout=ASSET_IO_TIMEOUT_SECONDS):
    return subprocess.run(
        ["gh", "api", "-H", "Accept: application/octet-stream", f"repos/{repo}/releases/assets/{asset_id}"],
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=timeout).stdout


def _upload_release_asset(upload_base, name, raw_text, *, timeout=ASSET_IO_TIMEOUT_SECONDS):
    # Write to a temp file so gh api sends an explicit Content-Length header to uploads.github.com (no chunked stdin).
    with tempfile.TemporaryDirectory() as tmp:
        payload_path = Path(tmp) / name
        payload_path.write_text(raw_text, encoding="utf-8")
        out = subprocess.run([
            "gh", "api", "-X", "POST", "-H", "Content-Type: application/json",
            f"{upload_base}?name={quote(name, safe='.')}", "--input",
            str(payload_path)
        ], capture_output=True, text=True, encoding="utf-8", check=True, timeout=timeout).stdout
    return json.loads(out) if out.strip() else {}


def _upload_base(repo, release):
    raw = release.get("upload_url") or ""
    if raw:
        return re.sub(r"\{.*$", "", raw)
    return f"https://uploads.github.com/repos/{repo}/releases/{release['id']}/assets"


def ensure_state_release(repo, tag=LEDGER_TAG, api=gh, *, sleep=time.sleep):
    """Ensure the state GitHub Release exists for immutable revisioned ledger assets."""
    encoded_tag = quote(tag, safe="")
    try:
        return api("GET", f"repos/{repo}/releases/tags/{encoded_tag}")
    except Exception as exc:
        if _http_status(exc) != 404:
            raise
    try:
        return api(
            "POST", f"repos/{repo}/releases", {
                "tag_name": tag,
                "name": "tlx.ops benchmark step ledger",
                "body": "Immutable per-revision tlx.ops nightly step ledgers.",
                "prerelease": True,
                "make_latest": "false",
            })
    except Exception as post_exc:
        if _http_status(post_exc) != 422:
            raise
        for retry in range(2):
            try:
                return api("GET", f"repos/{repo}/releases/tags/{encoded_tag}")
            except Exception as get_exc:
                if _http_status(get_exc) == 404:
                    if retry == 0:
                        sleep(1)
                        continue
                    raise post_exc from get_exc
                raise
        raise post_exc


def _platform_revisions(repo, release_id, platform, api=gh):
    assets = api("GET", f"repos/{repo}/releases/{release_id}/assets?per_page=100", paginate=True)
    revs = []
    for asset in assets:
        rev = _ledger_revision(asset.get("name"), platform)
        if rev is not None:
            revs.append((rev, asset))
    revs.sort(key=lambda item: item[0])
    return revs


def _load_latest_revision(repo, release_id, platform, *, api=gh, download=None):
    revs = _platform_revisions(repo, release_id, platform, api=api)
    uploaded = [(rev, asset) for rev, asset in revs if asset.get("state", "uploaded") == "uploaded"]
    if not uploaded:
        return empty_ledger(platform), 0, revs
    rev, latest = uploaded[-1]
    raw = (download or _download_release_asset)(repo, latest["id"])
    return _normalize_ledger(json.loads(raw), platform), rev, revs


def fetch_remote_ledger(repo, platform, *, tag=LEDGER_TAG, api=gh, download=None):
    """Fetch (ledger, rev) from the newest uploaded revision asset on the state release."""
    _validate_platform(platform)
    try:
        release = api("GET", f"repos/{repo}/releases/tags/{quote(tag, safe='')}")
    except Exception as exc:
        if _http_status(exc) == 404:
            return empty_ledger(platform), 0
        raise
    for attempt in range(3):
        try:
            ledger, rev, _ = _load_latest_revision(repo, release["id"], platform, api=api, download=download)
            return ledger, rev
        except Exception as exc:
            if _http_status(exc) == 404 and attempt < 2:
                continue
            raise
    raise RuntimeError(f"Failed to download latest revision for {ledger_name(platform)}")


def _asset_age_at_least(asset, now_dt, minutes):
    stamp = asset.get("updated_at") or asset.get("created_at")
    if not stamp:
        return False
    try:
        return (now_dt - _parse_iso(stamp)) >= datetime.timedelta(minutes=minutes)
    except ValueError:
        return False


def _asset_created_at_least(asset, now_dt, minutes):
    stamp = asset.get("created_at") or asset.get("updated_at")
    if not stamp:
        return False
    try:
        return (now_dt - _parse_iso(stamp)) >= datetime.timedelta(minutes=minutes)
    except ValueError:
        return False


def _prune_old_revisions(repo, revs, keep_revisions, base_rev, new_rev, now_dt, *, api=gh,
                         min_prune_age_minutes=MIN_PRUNE_AGE_MINUTES, max_platform_assets=MAX_PLATFORM_ASSETS):
    uploaded_older = [(rev, asset)
                      for rev, asset in revs
                      if rev < new_rev and asset.get("state", "uploaded") == "uploaded"]
    keep_older = max(keep_revisions - 1, 0)
    beyond_window = uploaded_older[:-keep_older] if keep_older else uploaded_older
    # Keep recent revisions for at least min_prune_age_minutes (> CI job timeout) so paused writers still hit 422.
    # Enforce max_platform_assets as a hard ceiling so burst traffic stays far below GitHub's 1,000-asset release cap.
    overflow = max(len(uploaded_older) + 1 - max_platform_assets, 0)
    to_delete = []
    for idx, item in enumerate(beyond_window):
        if idx < overflow or _asset_created_at_least(item[1], now_dt, min_prune_age_minutes):
            to_delete.append(item)
    # Never delete partial assets at or above base_rev (may belong to a concurrent in-flight upload).
    stale_incomplete = [(rev, asset)
                        for rev, asset in revs
                        if rev < base_rev and asset.get("state", "uploaded") != "uploaded"]
    for _, asset in to_delete + stale_incomplete:
        try:
            api("DELETE", f"repos/{repo}/releases/assets/{asset['id']}")
        except Exception as exc:
            if _http_status(exc) != 404:
                print(f"warning: failed to prune {asset.get('name')}: {exc}", file=sys.stderr)


def _reconcile_ambiguous_upload(repo, release_id, platform, next_rev, expected_digest, api=gh):
    """Check whether a timed-out or 5xx upload actually committed our exact bytes at next_rev."""
    try:
        revs = _platform_revisions(repo, release_id, platform, api=api)
    except Exception:
        return False
    match = next((asset for rev, asset in revs if rev == next_rev), None)
    return bool(match and match.get("state") == "uploaded" and match.get("digest") == expected_digest)


def update_remote_ledger(repo, platform, mutate, *, tag=LEDGER_TAG, api=gh, download=None, upload=None, max_attempts=6,
                         keep_revisions=KEEP_REVISIONS, min_prune_age_minutes=MIN_PRUNE_AGE_MINUTES, now=None,
                         sleep=time.sleep):
    """Atomically read, mutate and CAS-upload ledger.<platform>.revNNNNNN.json on the state release."""
    _validate_platform(platform)
    release = ensure_state_release(repo, tag=tag, api=api, sleep=sleep)
    release_id = release["id"]
    base_url = _upload_base(repo, release)
    upload_fn = upload or _upload_release_asset
    for attempt in range(max_attempts):
        try:
            ledger, base_rev, revs = _load_latest_revision(repo, release_id, platform, api=api, download=download)
        except Exception as exc:
            if _http_status(exc) == 404 and attempt + 1 < max_attempts:
                continue
            raise
        next_rev = base_rev + 1
        now_dt = _utc_now(now)
        blocking = next(
            (asset for rev, asset in revs if rev == next_rev and asset.get("state", "uploaded") != "uploaded"), None)
        if blocking is not None:
            if _asset_age_at_least(blocking, now_dt, STALE_STARTER_MINUTES):
                # Re-check current asset state before deleting so a writer that just finished is never deleted.
                try:
                    current = api("GET", f"repos/{repo}/releases/assets/{blocking['id']}")
                except Exception as exc:
                    if _http_status(exc) == 404:
                        current = None
                    else:
                        raise
                if current is not None and current.get("state", "uploaded") == "uploaded":
                    if attempt + 1 < max_attempts:
                        continue
                    raise RuntimeError(f"Exhausted {max_attempts} CAS attempts updating {ledger_name(platform)}")
                if current is not None:
                    try:
                        api("DELETE", f"repos/{repo}/releases/assets/{blocking['id']}")
                    except Exception as exc:
                        if _http_status(exc) != 404:
                            raise
                # Reload once so we can immediately use the cleared slot even on the last attempt.
                ledger, base_rev, revs = _load_latest_revision(repo, release_id, platform, api=api, download=download)
                next_rev = base_rev + 1
            elif attempt + 1 < max_attempts:
                sleep(min(2**attempt, 16))
                continue
            else:
                raise RuntimeError(
                    f"Blocked by active incomplete upload for {ledger_revision_name(platform, next_rev)}")
        result = mutate(ledger)
        name = ledger_revision_name(platform, next_rev)
        raw = json.dumps(ledger, indent=2, sort_keys=True) + "\n"
        expected_digest = f"sha256:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"
        committed = False
        try:
            uploaded = upload_fn(base_url, name, raw)
        except subprocess.TimeoutExpired:
            if _reconcile_ambiguous_upload(repo, release_id, platform, next_rev, expected_digest, api=api):
                committed = True
            else:
                raise
        except Exception as exc:
            status = _http_status(exc)
            if status in (409, 422) and attempt + 1 < max_attempts:
                continue
            if status is not None and 500 <= status < 600 and _reconcile_ambiguous_upload(
                    repo, release_id, platform, next_rev, expected_digest, api=api):
                committed = True
            else:
                raise
        if not committed:
            valid_upload = (isinstance(uploaded, dict) and uploaded.get("state") == "uploaded"
                            and uploaded.get("name") == name and uploaded.get("id") is not None)
            if not valid_upload:
                if isinstance(uploaded,
                              dict) and uploaded.get("id") is not None and uploaded.get("state") != "uploaded":
                    try:
                        api("DELETE", f"repos/{repo}/releases/assets/{uploaded['id']}")
                    except Exception:
                        pass
                raise RuntimeError(f"Incomplete or invalid release asset upload for {name}: {uploaded!r}")
        _prune_old_revisions(repo, revs, keep_revisions, base_rev, next_rev, now_dt, api=api,
                             min_prune_age_minutes=min_prune_age_minutes)
        return ledger, result
    raise RuntimeError(f"Exhausted {max_attempts} CAS attempts updating {ledger_name(platform)}")


def _utc_now(now=None):
    if now is None:
        return datetime.datetime.now(datetime.timezone.utc)
    if isinstance(now, str):
        return _parse_iso(now)
    return now if now.tzinfo else now.replace(tzinfo=datetime.timezone.utc)


def _parse_iso(text):
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))


def _lease_expired(entry, now, lease_hours):
    if entry.get("status") != "queued":
        return False
    queued_at = entry.get("queued_at")
    if not queued_at:
        return True
    return (now - _parse_iso(queued_at)) >= datetime.timedelta(hours=lease_hours)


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


def _history_index(nights):
    hist = {}
    for night in sorted(nights or (), key=lambda n: n["date"]):
        mode = regime(night)
        for op, result in night.get("ops", {}).items():
            for case in result.get("cases", []):
                if valid(case):
                    hist.setdefault((op, case["direction"], case["key"], mode),
                                    []).append({"date": night["date"], "value": level(case)})
    return hist


def ingest(ledger, alerts, *, budget=DEFAULT_BUDGET, max_retries=DEFAULT_MAX_RETRIES, existing_issues=None, nights=None,
           now=None, lease_hours=DEFAULT_QUEUE_LEASE_HOURS):
    """Add per-case steps without blocking batches by title, and admit up to `budget` steps for GPU verification."""
    now_dt = _utc_now(now)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    _normalize_ledger(ledger, ledger["platform"])
    steps = ledger["steps"]
    seen_markers = _marker_index(existing_issues)
    hist = _history_index(nights) if nights else None
    for alert in alerts:
        if alert["platform"] != ledger["platform"]:
            continue
        mode = regime({"timing": alert.get("environment", {}).get("timing")})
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
                    "queued_at": None,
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
                entry["queued_at"] = None
            if hist is not None and entry["status"] in ("pending", "observe_recurring"):
                prior = [
                    p for p in hist.get((alert["op"], alert["direction"], case["key"], mode), ()) if p["date"] < onset
                ]
                returns, max_run = recurring_low_stats(prior, case["current"], case["baseline"], day(onset))
                entry["recurring"] = {"returns": returns, "max_prior_low_run": max_run}
                if returns >= STEP_RECURRING_RETURNS and len(entry["low_dates"]) <= max(2, max_run):
                    entry["status"] = "observe_recurring"
                elif entry["status"] == "observe_recurring":
                    entry["status"] = "pending"

    for entry in steps.values():
        if _lease_expired(entry, now_dt, lease_hours):
            entry["queued_at"] = None
            entry["status"] = "inconclusive"
            entry["verification"] = {"status": "inconclusive", "reason": "verification lease expired"}

    eligible = [
        entry for entry in steps.values()
        if entry["status"] == "pending" or (entry["status"] == "inconclusive" and entry["retries"] < max_retries)
    ]
    buckets = {}
    for entry in eligible:
        buckets.setdefault((entry["op"], entry["direction"]), []).append(entry)
    for rows in buckets.values():
        rows.sort(key=lambda e: (e["first_seen"], e["case_key"], e["step_id"]))
    cursor = ledger["bucket_cursor"]
    ordered_keys = sorted(buckets, key=lambda k:
                          (cursor.get(f"{k[0]}|{k[1]}", 0), buckets[k][0]["first_seen"], k[0], k[1]))

    selected = []
    limit = max(0, budget)
    while len(selected) < limit and ordered_keys:
        next_keys = []
        for key in ordered_keys:
            if len(selected) >= limit:
                break
            selected.append(buckets[key].pop(0))
            if buckets[key]:
                next_keys.append(key)
        ordered_keys = next_keys

    dispatched = []
    for entry in selected:
        if entry["status"] == "inconclusive":
            entry["retries"] += 1
        entry["attempt"] += 1
        entry["status"] = "queued"
        entry["queued_at"] = now_iso
        ledger["dispatch_seq"] += 1
        cursor[f"{entry['op']}|{entry['direction']}"] = ledger["dispatch_seq"]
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
    entry["queued_at"] = None
    entry["verification"] = copy.deepcopy(result)
    return True


def _group_key(entry, kind):
    timing = tuple(sorted((entry["alert"].get("environment", {}).get("timing") or {}).items()))
    spec = entry["spec"]
    return (kind, entry["platform"], entry["op"], entry["direction"], timing, spec["good_sha"], spec["bad_sha"])


def _merged_alert(entries):
    ordered = sorted(entries, key=lambda e: (e["alert"]["cases"][0]["ratio"], e["case_key"], e["step_id"]))
    base = copy.deepcopy(ordered[0]["alert"])
    base["cases"] = [copy.deepcopy(e["alert"]["cases"][0]) for e in ordered]
    base["episodes"] = sorted({e["step_id"] for e in ordered})
    base["median_ratio"] = ordered[len(ordered) // 2]["alert"]["cases"][0]["ratio"]
    return base


def _format_verification_block(entries, kind):
    lines = ["", "## Same-GPU verification", ""]
    if kind == "perf-regression":
        for entry in entries:
            v = entry.get("verification") or {}
            good, bad, ratio, req = v.get("good_tflops"), v.get("bad_tflops"), v.get("ratio"), v.get("required_ratio")
            loss = f"{(1 - ratio) * 100:.1f}%" if isinstance(ratio, (int, float)) else "not available"
            detail = (f"`{entry['case_key']}`: good `{good:.2f}` vs bad `{bad:.2f}` TFLOP/s "
                      f"(loss {loss}, required ratio <= {req:.4f})."
                      if isinstance(good, (int, float)) and isinstance(bad, (int, float))
                      and isinstance(req, (int, float)) else f"`{entry['case_key']}` reproduced on one GPU.")
            if v.get("run_url"):
                detail += f" [Run]({v['run_url']})."
            lines.append(f"- {detail}")
            if v.get("ir_brief"):
                lines.extend(
                    ["", v["ir_brief"], "", "Endpoint IR diff covers the full range and is not a first-bad commit."])
        if len(entries) > 1:
            lines.extend([
                "",
                "Only the representative case is bisected automatically. Sharing one good/bad range does not establish "
                "a single root cause; verify recovery on each case before closing.",
            ])
    else:
        for entry in entries:
            v = entry.get("verification") or {}
            reason = v.get("reason") or ("awaiting GPU verification budget"
                                         if entry["status"] == "pending" else "inconclusive")
            detail = (f"`{entry['case_key']}`: unattributed drop across {len(entry['low_dates'])} night(s) "
                      f"({entry['low_dates'][0]} to {entry['low_dates'][-1]}), status `{entry['status']}` ({reason}).")
            if v.get("run_url"):
                detail += f" [Latest attempt]({v['run_url']})."
            lines.append(f"- {detail}")
    return "\n".join(lines)


def _issue_body_with_verification(entries, kind, repo, run_url, commit_dates):
    merged = _merged_alert(entries)
    base = issue_body(merged, repo, run_url, commit_dates)
    block = _format_verification_block(entries, kind)
    first_marker = f"<!-- tlx-perf-episode: {merged['episodes'][0]} -->"
    if first_marker in base:
        before, _, rest = base.partition(first_marker)
        return before.rstrip() + "\n" + block + "\n\n" + first_marker + rest
    markers = "\n".join(f"<!-- tlx-perf-episode: {ep} -->" for ep in merged["episodes"])
    return base + "\n" + block + "\n\n" + markers


def _claim_active(entry, now_dt, claim_minutes=DEFAULT_CLAIM_LEASE_MINUTES):
    owner = entry.get("filing_owner")
    claimed_at = entry.get("filing_at")
    if not owner or not claimed_at:
        return False
    return (now_dt - _parse_iso(claimed_at)) < datetime.timedelta(minutes=claim_minutes)


def _followup_spec(entry, issue_number):
    spec = entry["spec"]
    return {
        "issue_number": issue_number,
        "op": spec["op"],
        "direction": spec["direction"],
        "key": spec["key"],
        "platform": spec["platform"],
        "good_sha": spec["good_sha"],
        "bad_sha": spec["bad_sha"],
        "required_ratio": spec["required_ratio"],
        "space": spec.get("space"),
    }


def _eligible_filing_candidates(ledger, escalation_nights, now_dt, lease_hours):
    return [
        entry for entry in ledger["steps"].values()
        if entry["issue_number"] is None and (entry["status"] == "reproduced" or (
            (entry["status"] in ("inconclusive", "pending") or _lease_expired(entry, now_dt, lease_hours))
            and len(entry["low_dates"]) >= escalation_nights))
    ]


def reconcile_and_file(ledger, repo, run_url, api=gh, *, escalation_nights=DEFAULT_ESCALATION_NIGHTS, now=None,
                       lease_hours=DEFAULT_QUEUE_LEASE_HOURS, only_owner=None):
    """Reconcile against existing episode markers, then file grouped same-range reproduced or persistent steps."""
    now_dt = _utc_now(now)
    candidates = _eligible_filing_candidates(ledger, escalation_nights, now_dt, lease_hours)
    if only_owner is not None:
        candidates = [e for e in candidates if e.get("filing_owner") == only_owner]
    if not candidates:
        return []
    labelled = api("GET", f"repos/{repo}/issues?state=all&labels=perf-regression&per_page=100", paginate=True)
    seen = _marker_index(labelled)
    open_numbers = {i["number"] for i in labelled if "pull_request" not in i and i.get("state", "open") == "open"}
    filed_groups = {
        _group_key(e, e["issue_kind"] or "perf-regression"): e["issue_number"]
        for e in ledger["steps"].values()
        if e.get("issue_number") in open_numbers
    }
    groups = {}
    for entry in sorted(candidates, key=lambda e: (e["first_seen"], e["step_id"])):
        step_id = entry["step_id"]
        kind = "perf-regression" if entry["status"] == "reproduced" else "unattributed"
        if step_id in seen:
            entry["issue_number"] = seen[step_id]
            entry["issue_kind"] = entry["issue_kind"] or kind
            entry["status"] = "filed"
            entry["queued_at"] = None
            entry["filing_owner"] = None
            entry["filing_at"] = None
            continue
        gkey = _group_key(entry, kind)
        if gkey in filed_groups:
            entry["issue_number"] = filed_groups[gkey]
            entry["issue_kind"] = kind
            entry["status"] = "filed"
            entry["queued_at"] = None
            entry["filing_owner"] = None
            entry["filing_at"] = None
            continue
        groups.setdefault(gkey, []).append(entry)

    filed = []
    commit_dates = {}
    for key, entries in groups.items():
        kind = key[0]
        ordered = sorted(entries, key=lambda e: (e["alert"]["cases"][0]["ratio"], e["case_key"], e["step_id"]))
        spec = ordered[0]["spec"]
        for sha in (spec["good_sha"], spec["bad_sha"]):
            if sha not in commit_dates:
                commit_dates[sha] = api("GET", f"repos/{repo}/commits/{sha}")["commit"]["committer"]["date"]
        body = _issue_body_with_verification(ordered, kind, repo, run_url, commit_dates)
        title = issue_title(ordered[0]["alert"])
        if kind == "unattributed" and len(ordered) == 1:
            title = f"{title} ({ordered[0]['case_key'].rsplit('/', 1)[-1]})"
        issue = api("POST", f"repos/{repo}/issues",
                    {"title": title, "body": body, "labels": ["nightly", "perf-regression"]})
        for entry in ordered:
            entry["issue_number"] = issue["number"]
            entry["issue_kind"] = kind
            entry["status"] = "filed"
            entry["queued_at"] = None
            entry["filing_owner"] = None
            entry["filing_at"] = None
            seen[entry["step_id"]] = issue["number"]
        filed.append({
            "step_ids": [e["step_id"] for e in ordered],
            "issue_number": issue["number"],
            "kind": kind,
            "url": issue["html_url"],
            "followup": _followup_spec(ordered[0], issue["number"]) if kind == "perf-regression" else None,
        })
    return filed


def _record_verify_batch(ledger, results, ir_briefs, run_url):
    accepted = []
    for res in results:
        if not res.get("verify_only"):
            continue
        step_id = res.get("step_id")
        attempt = res.get("attempt")
        raw_status = res.get("status")
        status = raw_status if raw_status in ("reproduced", "not_reproduced", "inconclusive") else "inconclusive"
        ir_key = (res.get("op"), res.get("key"), res.get("good_sha"), res.get("bad_sha"))
        ir_brief = ir_briefs.get(ir_key)
        if ir_brief is None:
            ir_brief = ir_briefs.get((res.get("good_sha"), res.get("bad_sha")))
        payload = {
            "status": status,
            "reason": res.get("reason") or (f"unexpected status: {raw_status}" if status != raw_status else ""),
            "good_tflops": res.get("good_tflops"),
            "bad_tflops": res.get("bad_tflops"),
            "ratio": res.get("ratio"),
            "required_ratio": res.get("required_ratio"),
            "run_url": run_url,
            "ir_brief": ir_brief,
        }
        if record_verification(ledger, step_id, attempt, payload):
            accepted.append(step_id)
    return accepted


def _group_claim_id(entry):
    kind = "perf-regression" if entry["status"] == "reproduced" else "unattributed"
    return json.dumps(_group_key(entry, kind), separators=(",", ":"))


def _group_claim_active(claim, now_dt, claim_minutes=DEFAULT_CLAIM_LEASE_MINUTES):
    if not isinstance(claim, dict) or not claim.get("owner") or not claim.get("at"):
        return False
    return (now_dt - _parse_iso(claim["at"])) < datetime.timedelta(minutes=claim_minutes)


def _claim_candidates(ledger, owner_id, escalation_nights, now_dt, lease_hours):
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    claims = ledger.setdefault("filing_claims", {})
    claimed_steps, claimed_groups = [], set()
    for entry in _eligible_filing_candidates(ledger, escalation_nights, now_dt, lease_hours):
        gid = _group_claim_id(entry)
        existing = claims.get(gid)
        if _group_claim_active(existing, now_dt) and existing.get("owner") != owner_id:
            continue
        claims[gid] = {"owner": owner_id, "at": now_iso}
        entry["filing_owner"] = owner_id
        entry["filing_at"] = now_iso
        claimed_steps.append(entry["step_id"])
        claimed_groups.add(gid)
    return claimed_steps, sorted(claimed_groups)


def _batch_followups(ledger, batch_id, existing_bisect_issues):
    acked = set(ledger.setdefault("acked_followups", []))
    pending = ledger.setdefault("pending_followups", {})
    out = []
    for key, item in sorted(pending.items()):
        issue_no = int(key)
        if issue_no in acked or issue_no in existing_bisect_issues:
            continue
        if batch_id is not None and item.get("batch_id") not in (None, batch_id):
            continue
        out.append(copy.deepcopy(item["spec"]))
    return out


def _ack_followups(ledger, existing_bisect_issues):
    if not existing_bisect_issues:
        return
    pending = ledger.setdefault("pending_followups", {})
    acked = set(ledger.setdefault("acked_followups", []))
    for issue_no in existing_bisect_issues:
        pending.pop(str(issue_no), None)
        if issue_no not in acked:
            acked.add(issue_no)
            ledger["acked_followups"].append(issue_no)


def _commit_filed_outcomes(ledger, outcomes, existing_bisect_issues, *, owner_id=None, claimed_groups=(),
                           batch_id=None):
    _ack_followups(ledger, existing_bisect_issues)
    claims = ledger.setdefault("filing_claims", {})
    for gid in claimed_groups:
        if (claims.get(gid) or {}).get("owner") == owner_id:
            claims.pop(gid, None)
    pending = ledger.setdefault("pending_followups", {})
    acked = set(ledger.setdefault("acked_followups", []))
    for step_id, info in outcomes.items():
        entry = ledger["steps"].get(step_id)
        if entry is None:
            continue
        entry["issue_number"] = info["issue_number"]
        entry["issue_kind"] = info["issue_kind"]
        entry["status"] = "filed"
        entry["queued_at"] = None
        entry["filing_owner"] = None
        entry["filing_at"] = None
    for info in outcomes.values():
        followup = info.get("followup")
        if followup and followup["issue_number"] not in acked and followup["issue_number"] not in existing_bisect_issues:
            pending.setdefault(str(followup["issue_number"]), {"batch_id": batch_id, "spec": followup})
    return _batch_followups(ledger, batch_id, existing_bisect_issues)


def apply_verify_results(ledger, results, ir_briefs, repo, run_url, *, api=gh,
                         escalation_nights=DEFAULT_ESCALATION_NIGHTS, now=None, lease_hours=DEFAULT_QUEUE_LEASE_HOURS,
                         existing_bisect_issues=(), batch_id=None):
    """Record a batch of verify_only results locally, reconcile once, and return unacked follow-up bisects."""
    _normalize_ledger(ledger, ledger["platform"])
    existing = {int(n) for n in existing_bisect_issues if n is not None}
    accepted = _record_verify_batch(ledger, results, ir_briefs, run_url)
    filed = reconcile_and_file(ledger, repo, run_url, api=api, escalation_nights=escalation_nights, now=now,
                               lease_hours=lease_hours) if accepted else []
    outcomes = {}
    for item in filed:
        for sid in item["step_ids"]:
            outcomes[sid] = {
                "issue_number": item["issue_number"], "issue_kind": item["kind"], "followup": item["followup"]
            }
    followups = _commit_filed_outcomes(ledger, outcomes, existing, batch_id=batch_id)
    return {"accepted": accepted, "filed": filed, "followups": followups}


def remote_reconcile_and_file(repo, platform, run_url, *, owner_id, tag=LEDGER_TAG, api=gh, download=None, upload=None,
                              escalation_nights=DEFAULT_ESCALATION_NIGHTS, now=None,
                              lease_hours=DEFAULT_QUEUE_LEASE_HOURS, results=(), ir_briefs=None,
                              existing_bisect_issues=(), batch_id=None):
    """Two-phase CAS: claim groups under CAS first, POST issues once outside CAS, then commit outcomes under CAS."""
    now_dt = _utc_now(now)
    existing = {int(n) for n in existing_bisect_issues if n is not None}
    ir_briefs = ir_briefs or {}

    def phase1(ledger):
        accepted = _record_verify_batch(ledger, results, ir_briefs, run_url) if results else []
        claimed_steps, claimed_groups = _claim_candidates(ledger, owner_id, escalation_nights, now_dt, lease_hours)
        _ack_followups(ledger, existing)
        return accepted, claimed_steps, claimed_groups

    snapshot, (accepted, claimed, claimed_groups) = update_remote_ledger(repo, platform, phase1, tag=tag, api=api,
                                                                         download=download, upload=upload, now=now_dt)
    if not claimed:
        return snapshot, {
            "accepted": accepted, "filed": [], "followups": _batch_followups(snapshot, batch_id, existing)
        }

    work = copy.deepcopy(snapshot)
    filed = reconcile_and_file(work, repo, run_url, api=api, escalation_nights=escalation_nights, now=now_dt,
                               lease_hours=lease_hours, only_owner=owner_id)
    followup_by_issue = {item["issue_number"]: item["followup"] for item in filed if item.get("followup")}
    # Also synthesize a follow-up for marker-recovered perf-regression issues (e.g. crash between POST and phase 2).
    acked = set(snapshot.get("acked_followups", []))
    for sid in claimed:
        entry = work["steps"].get(sid)
        if not entry or not entry.get("issue_number"):
            continue
        issue_no = entry["issue_number"]
        if entry.get("issue_kind") == "perf-regression" and issue_no not in followup_by_issue and issue_no not in acked:
            followup_by_issue[issue_no] = _followup_spec(entry, issue_no)
    outcomes = {}
    for sid in claimed:
        entry = work["steps"].get(sid)
        if entry and entry.get("issue_number"):
            outcomes[sid] = {
                "issue_number": entry["issue_number"],
                "issue_kind": entry.get("issue_kind") or "perf-regression",
                "followup": followup_by_issue.get(entry["issue_number"]),
            }

    ledger, followups = update_remote_ledger(
        repo, platform, lambda l: _commit_filed_outcomes(l, outcomes, existing, owner_id=owner_id, claimed_groups=
                                                         claimed_groups, batch_id=batch_id), tag=tag, api=api,
        download=download, upload=upload, now=now_dt)
    return ledger, {"accepted": accepted, "filed": filed, "followups": followups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest")
    ing.add_argument("--ledger", required=True)
    ing.add_argument("--platform", required=True)
    ing.add_argument("--regressions", required=True)
    ing.add_argument("--history", help="directory of nightly summary JSONs for recurring-oscillation gating")
    ing.add_argument("--out-specs", required=True)
    ing.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ing.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ing.add_argument("--lease-hours", type=int, default=DEFAULT_QUEUE_LEASE_HOURS)
    ing.add_argument("--remote", action="store_true",
                     help="read/write immutable revision assets on the state GitHub Release")
    ing.add_argument("--tag", default=LEDGER_TAG)
    ing.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", REPO))

    rec = sub.add_parser("reconcile-file")
    rec.add_argument("--ledger", required=True)
    rec.add_argument("--platform", required=True)
    rec.add_argument("--run-url", required=True)
    rec.add_argument("--out-filed", required=True)
    rec.add_argument("--escalation-nights", type=int, default=DEFAULT_ESCALATION_NIGHTS)
    rec.add_argument("--lease-hours", type=int, default=DEFAULT_QUEUE_LEASE_HOURS)
    rec.add_argument("--remote", action="store_true",
                     help="read/write immutable revision assets on the state GitHub Release")
    rec.add_argument("--tag", default=LEDGER_TAG)
    rec.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", REPO))

    args = parser.parse_args()
    if args.cmd == "ingest":
        alerts = json.loads(Path(args.regressions).read_text(encoding="utf-8"))
        nights = read_summaries(args.history).get(args.platform, []) if args.history else None
        existing = gh("GET", f"repos/{args.repo}/issues?state=all&labels=perf-regression&per_page=100",
                      paginate=True) if args.remote else None
        if args.remote:
            ledger, specs = update_remote_ledger(
                args.repo, args.platform,
                lambda l: ingest(l, alerts, budget=args.budget, max_retries=args.max_retries, existing_issues=existing,
                                 nights=nights, lease_hours=args.lease_hours)[1], tag=args.tag)
        else:
            ledger = load_ledger(args.ledger, args.platform)
            ledger, specs = ingest(ledger, alerts, budget=args.budget, max_retries=args.max_retries,
                                   existing_issues=existing, nights=nights, lease_hours=args.lease_hours)
        save_ledger(args.ledger, ledger)
        Path(args.out_specs).write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
        print(f"{args.platform}: dispatched {len(specs)} step(s)")
    else:
        if args.remote:
            owner_id = f"reconcile-{os.environ.get('GITHUB_RUN_ID', 'local')}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
            ledger, outcome = remote_reconcile_and_file(args.repo, args.platform, args.run_url, owner_id=owner_id,
                                                        tag=args.tag, escalation_nights=args.escalation_nights,
                                                        lease_hours=args.lease_hours)
            filed = outcome["filed"]
        else:
            ledger = load_ledger(args.ledger, args.platform)
            filed = reconcile_and_file(ledger, args.repo, args.run_url, escalation_nights=args.escalation_nights,
                                       lease_hours=args.lease_hours)
        save_ledger(args.ledger, ledger)
        Path(args.out_filed).write_text(json.dumps(filed, indent=2) + "\n", encoding="utf-8")
        print(f"{args.platform}: filed {len(filed)} issue(s)")


if __name__ == "__main__":
    main()
