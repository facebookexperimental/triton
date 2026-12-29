#!/usr/bin/env python3
"""Publish and render the tlx.ops benchmark dashboard.

  summarize DIR --platform P --version V --sha S --out FILE [--ci C --ci-run URL] [--run-id ID --run-attempt N]
      Condense one platform's python/test/tlx_benchmark artifacts into the
      public summary uploaded to the 'tlx-ops-bench' release. Raw artifacts
      carry the runner's hostname, GPU UUID and process list, so only
      benchmark fields are copied. A stable digest of the benchmark host
      lets readers group nights without publishing the hostname or GPU UUID.
  archive SUMMARY [--run-id ID --run-attempt N] [--no-canonical]
      Upload an immutable copy of SUMMARY to 'tlx-ops-bench-archive' keyed by
      date, platform, run id and attempt, and update that platform's canonical
      manifest unless --no-canonical is set.
  prune KEEP
      Keep the last KEEP nights of summaries on 'tlx-ops-bench', deleting a
      stale summary only after verifying its SHA-256 in 'tlx-ops-bench-archive'.
  report SUMMARY [--regressions FILE]
      Markdown for the run summary: the commit's TLX test status, cases below
      the perf floor or in error, and the night's regressions.
  render OUTDIR [--from DIR]
      Write OUTDIR/index.html from every summary on the release (or in DIR,
      for a local preview), for pages.yml to mount at /bench/. The page is
      tlx_ops_bench_dashboard.html with summaries and annotations.json from
      the 'tlx-ops-bench' release and monthly tlx-ops-push-<line>-YYYY-MM releases.
      For each release branch and GPU, show the last valid push on each of the
      latest 60 UTC dates with pushes. Local previews read annotations.json
      from DIR when present. The page adds LLVM pin and upstream bundle events
      from measured wheel commits. It does not write the curated catalog.

      Curated rows require date (YYYYMMDD) and title. An omitted platform
      or op means all platforms or all ops. Optional direction and nonempty
      case_keys narrow an op. date_by_platform overrides the default date.
      type is info (default), culprit (confirmed, with a PR), or recovery.
      kind describes the subject, such as measurement or upstream. Group
      related rows by regression_id. Legacy fix and boundary roles still work.
      branch defaults to main. Use date_by_platform for the first affected runs.
      pr, upstream_pr, issues, and label are optional. Use baseline_break for a known
      measurement boundary. op_notes retain narrowly scoped evidence when
      the parent event applies more widely.

      Date annotations by the first benchmark night that includes the
      change, not by the PR or issue date.
"""
import argparse
import ast
import collections
import datetime as dt
import functools
import glob
import hashlib
import html
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from urllib.parse import urlencode

REPO = os.environ.get("GITHUB_REPOSITORY", "facebookexperimental/triton")
TAG = "tlx-ops-bench"
ARCHIVE_TAG = "tlx-ops-bench-archive"
ASSET = re.compile(r"^(\d{8})\.([a-z0-9]+)\.json$")
PUSH_ASSET = re.compile(r"push\.([1-9][0-9]*)\.([1-9][0-9]*)\.([a-z0-9]+)\.json")
ARCHIVE_ASSET = re.compile(r"^(\d{8})\.([a-z0-9]+)\.run(\d+)\.attempt(\d+)\.json$")
LEGACY_ARCHIVE_ASSET = re.compile(r"^(\d{8})\.([a-z0-9]+)\.legacy\.([0-9a-f]{12})\.json$")
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tlx_ops_bench_dashboard.html")
ANNOTATIONS = "annotations.json"
REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DTYPES = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "float8_e4m3fn": "fp8e4m3", "float8_e5m2": "fp8e5m2"
}
#: One letter per status in the rendered page's per-night arrays.
STATUS_CODE = {"ok": "o", "noisy": "n", "pip": "p", "error": "e"}
#: Each op's bench script under python/test/tlx_benchmark/, which ranks as that op's harness among suspect commits.
BENCH_SCRIPT = {
    "mm": "bench_mm.py", "addmm": "bench_addmm.py", "flash_attn": "bench_flash_attn.py", "flash_attn_mxfp8":
    "bench_flash_attn_mxfp8.py", "hstu_attn_dev": "bench_hstu_attn.py", "hstu_cross_attn": "bench_hstu_cross_attn.py",
    "kimi_delta_attention": "bench_kda.py", "kda_paged_prefill": "bench_kda_prefill.py", "kda_recurrent_decode":
    "bench_kda_decode.py"
}
#: Per-platform fields the page shows in its version panel, taken from the latest night.
PLATFORM_FIELDS = ("gpu", "driver", "torch", "runtime", "triton", "governed", "timing", "version", "sha", "ci")
#: The LLVM builds the wheel pins, as cmake/<name>-info.json.
LLVM_PINS = ("llvm", "amd-llvm", "meta-llvm", "meta-amd-llvm")
#: A case's night-over-night TLX TFLOP/s change that makes a perf event, if the night after still holds it.
EVENT_THRESHOLD = 0.10
#: Changed cases listed per op and direction in one event; the rest are counted.
EVENT_ROWS = 50
#: Suspect commits listed per op in one event; the rest are counted.
EVENT_SUSPECTS = 6
#: Per platform: its kernels' arch tag and its compiler backend, for ranking suspect commits.
PLATFORM_TARGET = {
    "b200": ("sm100", "third_party/nvidia/"), "h100": ("sm90", "third_party/nvidia/"), "mi350":
    ("gfx950", "third_party/amd/")
}
ARCH_TAG = re.compile(r"(?:sm|gfx)[0-9]+")
#: Each op's kernel directory under third_party/tlx/ops/kernels/.
KERNEL_DIR = {
    "mm": "mm", "addmm": "addmm", "bmm": "bmm", "flash_attn": "flash_attn", "flash_attn_mxfp8": "flash_attn_mxfp8",
    "hstu_attn_dev": "hstu_attn", "hstu_cross_attn": "hstu_cross_attn", "kimi_delta_attention": "kda",
    "kda_paged_prefill": "kda", "kda_recurrent_decode": "kda", "norm_fwd": "norm", "rmsnorm_cat": "norm", "moe_routing":
    "moe"
}
# Dispatch names the entry point, not the other kernels it calls.
SHARED_KERNELS = {
    ("addmm", "sm100"): {"mm/_sm100_core.py"},
    ("addmm", "sm90"): {"mm/sm90.py", "mm/_sm90_core.py"},
    ("addmm", "gfx950"): {"mm/gfx950.py"},
    ("moe", "gfx950"): {"mm/gfx950.py"},
    ("router_gemm", "sm100"): {"router_gemm/gfx950.py"},
    ("hstu_cross_attn", "gfx950"): {"flash_attn/gfx950.py", "hstu_attn/_stubs.py", "hstu_attn/_util.py"},
    ("flash_attn", "gfx950"): {"flash_attn_varlen/gfx950_bwd.py"},
    ("flash_attn_varlen_mxfp8", "gfx950"): {"flash_attn_mxfp8/gfx950.py"},
    ("grouped_gemm_mxfp8", "gfx950"): {"grouped_gemm/gfx950.py", "mm_mxfp/gfx950.py"},
    ("tpmoe_mxfp4", "gfx950"): {"moe_mxfp/gfx950.py", "collectives/fused/moe_finalize_sharded/gfx950.py"},
}
SHAPE_OWNERS = {
    "moe/_routing_shapes.py": "moe_routing",
    "moe/_shapes.py": "moe",
    "norm/_cat_shapes.py": "rmsnorm_cat",
    "kda/_prefill_shapes.py": "kda_paged_prefill",
    "kda/_decode_shapes.py": "kda_recurrent_decode",
}
DISPATCH = ("third_party/tlx/ops/__init__.py", "third_party/tlx/ops/_catalog.py",
            "third_party/tlx/ops/kernels/__init__.py", "third_party/tlx/language/tlx/hw/target.py")
#: A suspect's area by rank, most specific first.
AREA = {1: "kernel", 2: "shapes", 3: "dispatch", 4: "harness", 5: "compiler", 6: "compiler (common)", 7: "tlx lang"}
MEASURED = ("ok", "noisy", "pip")


def sh(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def input_params(label):
    """The `k=v` inputs of a case, parsed from the harness's `repr((args, kwargs))` label.

    dtype and direction are dropped: each is its own case field and page filter.
    """
    try:
        _, kwargs = ast.literal_eval(label)
    except (ValueError, SyntaxError, TypeError):
        return {"input": label}
    # Spaces dropped from values (a strides list) so an input reads as one token; strides last, after the sizes.
    params = {str(k): str(v).replace(" ", "") for k, v in kwargs.items() if k not in ("dtype", "dir")}
    return dict(sorted(params.items(), key=lambda kv: kv[0] == "strides"))


def summarize(args):
    ops, env = {}, {}
    # Recursive: a downloaded Actions artifact keeps the directories it was uploaded from.
    for path in sorted(glob.glob(os.path.join(args.dir, "**", "*.json"), recursive=True)):
        with open(path) as fh:
            artifact = json.load(fh)
        if not artifact.get("results"):
            continue
        env = artifact["env"]
        cases = [{
            "key": r["case"]["key"],
            "params": input_params(r["case"]["input"]),
            "direction": r["case"]["direction"],
            "dtype": DTYPES.get(r["case"]["dtype"], r["case"]["dtype"]),
            "status": r["status"],
            "speedup": r.get("speedup"),
            "tlx_tflops": (r.get("tlx") or {}).get("mean"),
            "tlx_p50": (r.get("tlx") or {}).get("p50"),
            "ref_tflops": (r.get("ref") or {}).get("mean"),
            "best_config": r.get("best_config"),
            "autotune": r.get("autotune", []),
            "notes": r.get("notes", []),
        } for r in artifact["results"]]
        op = artifact["results"][0]["case"]["op"]
        ops[op] = {
            "ref": env.get("ref"), "space": env.get("space"), "cold_compile": env.get("cold_compile"), "cases": cases
        }
    bench_ops = {f"test_op_perf[{script.removesuffix('.py')}]": op for op, script in BENCH_SCRIPT.items()}
    for path in sorted(glob.glob(os.path.join(args.dir, "**", "*.xml"), recursive=True)):
        for test in ET.parse(path).iter("testcase"):
            op = bench_ops.get(test.get("name"))
            skipped = test.find("skipped")
            if op is not None and skipped is not None:
                ops.setdefault(
                    op,
                    {"ref": None, "space": None, "cold_compile": None, "reason": skipped.get("message"), "cases": []})
    date = re.search(r"\.dev(\d{8})", args.version)
    gpu = env.get("gpu") or {}
    torch_version = env.get("torch") or ""
    rocm = re.search(r"\+rocm([\d.]+)", torch_version)
    # One benchmark job runs all ops on the same host. The publisher runs elsewhere.
    host = env.get("host")
    summary = {
        "schema": 2,
        "platform": args.platform,
        "machine": hashlib.sha256(f"tlx-ops-bench:{host}".encode()).hexdigest()[:12] if host else "unknown",
        "version": args.version,
        "sha": args.sha,
        "date": date.group(1) if date else None,
        "gpu": gpu.get("name"),
        "driver": gpu.get("driver"),
        "torch": torch_version,
        "runtime": f"CUDA {env['cuda']}" if env.get("cuda") else (f"ROCm {rocm.group(1)}" if rocm else None),
        "triton": env.get("triton"),
        "governed": (env.get("governed") or {}).get("applied", []),
        "timing": {k: env.get(k)
                   for k in ("latency_mode", "replicates")},
        "ci": {"tlx_test": args.ci, "run": args.ci_run} if args.ci else None,
        "ops": ops,
    }
    if os.environ.get("TLX_CACHE_FLUSH"):
        summary["cache_flush"] = os.environ["TLX_CACHE_FLUSH"]
    if getattr(args, "run_id", ""):
        summary["source"] = {"run_id": str(args.run_id), "run_attempt": str(getattr(args, "run_attempt", "") or "1")}
    with open(args.out, "w") as fh:
        json.dump(summary, fh)
    print(f"summarized {len(ops)} op(s) -> {args.out}")


def archive_quarter(date):
    if not re.fullmatch(r"\d{8}", str(date)):
        raise SystemExit(f"Invalid summary date for archive shard: {date!r}")
    month = int(date[4:6])
    if not 1 <= month <= 12:
        raise SystemExit(f"Invalid summary month for archive shard: {date!r}")
    return f"{date[:4]}-q{(month - 1) // 3 + 1}"


def archive_tag_for_date(date):
    return f"{ARCHIVE_TAG}-{archive_quarter(date)}"


def archive_asset_name(date, platform, run_id, run_attempt):
    return f"{date}.{platform}.run{run_id}.attempt{run_attempt}.json"


def legacy_archive_asset_name(date, platform, digest):
    return f"{date}.{platform}.legacy.{digest[:12]}.json"


def canonical_name(platform, quarter=None):
    return f"canonical.{platform}.{quarter}.json" if quarter else f"canonical.{platform}.json"


def asset_sha256(asset):
    digest = asset.get("digest") or ""
    return digest.removeprefix("sha256:") if digest.startswith("sha256:") else None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_archive_release(tag):
    try:
        return json.loads(sh("gh", "api", f"repos/{REPO}/releases/tags/{tag}"))
    except subprocess.CalledProcessError:
        try:
            sh("gh", "release", "create", tag, "--repo", REPO, "--prerelease", "--latest=false", "--title",
               f"tlx.ops nightly perf archive ({tag.removeprefix(ARCHIVE_TAG + '-')})", "--notes",
               "Immutable per-attempt tlx.ops nightly perf summaries and canonical manifests.")
        except subprocess.CalledProcessError:
            pass
        return json.loads(sh("gh", "api", f"repos/{REPO}/releases/tags/{tag}"))


def read_canonical_release(tag, platform, quarter, assets):
    name = canonical_name(platform, quarter)
    if name not in assets:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        sh("gh", "release", "download", tag, "--repo", REPO, "--pattern", name, "--dir", tmp)
        with open(os.path.join(tmp, name), encoding="utf-8") as fh:
            data = json.load(fh)
    if not isinstance(data, dict):
        raise SystemExit(f"Invalid canonical manifest {name}: expected a JSON object")
    return data


def archive(args):
    with open(args.summary, encoding="utf-8") as fh:
        summary = json.load(fh)
    date, platform = summary.get("date"), summary.get("platform")
    source = summary.get("source") or {}
    run_id = str(args.run_id or source.get("run_id") or "")
    run_attempt = str(args.run_attempt or source.get("run_attempt") or "1")
    if not (date and platform and run_id.isdigit() and run_attempt.isdigit()):
        raise SystemExit("archive requires date, platform, numeric run_id and numeric run_attempt")
    quarter = archive_quarter(date)
    tag = archive_tag_for_date(date)
    digest = file_sha256(args.summary)
    name = archive_asset_name(date, platform, run_id, run_attempt)
    release = ensure_archive_release(tag)
    assets = {a["name"]: a for a in release.get("assets", [])}
    if name in assets:
        existing = asset_sha256(assets[name])
        if existing != digest:
            raise SystemExit(f"Refusing to overwrite immutable archive asset {name}: "
                             f"existing digest {existing!r} != {digest!r}")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, name)
            shutil.copyfile(args.summary, target)
            sh("gh", "release", "upload", tag, target, "--repo", REPO)
        print(f"archived {name} -> {tag} (sha256:{digest})")
    if not args.no_canonical:
        manifest_name = canonical_name(platform, quarter)
        canonical = read_canonical_release(tag, platform, quarter, assets)
        canonical[date] = {
            "asset": name, "sha256": digest, "run_id": run_id, "run_attempt": run_attempt, "sha": summary.get("sha")
        }
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = os.path.join(tmp, manifest_name)
            with open(manifest_path, "w", encoding="utf-8") as fh:
                json.dump(canonical, fh, indent=2, sort_keys=True)
            sh("gh", "release", "upload", tag, manifest_path, "--repo", REPO, "--clobber")
        print(f"updated {manifest_name} in {tag} for {date} -> {name}")


def _asset_or_downloaded_sha256(tag, asset, tmp):
    digest = asset_sha256(asset)
    if digest:
        return digest
    sh("gh", "release", "download", tag, "--repo", REPO, "--pattern", asset["name"], "--dir", tmp)
    return file_sha256(os.path.join(tmp, asset["name"]))


def _find_archived_asset(archive_assets, date, platform, wanted_sha, *, tag=None, tmp=None):
    """Return an existing immutable archive asset matching (date, platform, sha), preferring run/attempt over legacy."""
    if not wanted_sha:
        return None
    legacy_match = None
    for name, asset in sorted(archive_assets.items()):
        m = ARCHIVE_ASSET.match(name)
        lm = None if m else LEGACY_ARCHIVE_ASSET.match(name)
        match = m or lm
        if not match or match.group(1) != date or match.group(2) != platform:
            continue
        archived_sha = asset_sha256(asset)
        if archived_sha is None and tag and tmp:
            archived_sha = _asset_or_downloaded_sha256(tag, asset, tmp)
        if archived_sha != wanted_sha:
            continue
        if m:
            return name
        if legacy_match is None:
            legacy_match = name
    return legacy_match


def _canonical_entry_for_asset(name, digest, summary_sha, *, hot_asset_id=None):
    m = ARCHIVE_ASSET.match(name)
    if m:
        entry = {"asset": name, "sha256": digest, "run_id": m.group(3), "run_attempt": m.group(4), "sha": summary_sha}
    else:
        entry = {"asset": name, "sha256": digest, "legacy": True, "sha": summary_sha}
    if hot_asset_id is not None:
        entry["hot_asset_id"] = hot_asset_id
    return entry


def backfill(args):
    """Archive unarchived hot summaries into quarterly shards without fabricating run ids or duplicating existing runs."""
    try:
        hot_release = json.loads(sh("gh", "api", f"repos/{REPO}/releases/tags/{TAG}"))
    except subprocess.CalledProcessError:
        print(f"no {TAG} release yet; nothing to backfill")
        return
    by_shard = collections.defaultdict(lambda: collections.defaultdict(list))
    for asset in hot_release.get("assets", []):
        m = ASSET.match(asset["name"])
        if m:
            date, platform = m.group(1), m.group(2)
            by_shard[archive_quarter(date)][platform].append((date, asset))

    uploaded, updated = 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for quarter, platforms in sorted(by_shard.items()):
            tag = f"{ARCHIVE_TAG}-{quarter}"
            if args.dry_run:
                try:
                    archive_release = json.loads(sh("gh", "api", f"repos/{REPO}/releases/tags/{tag}"))
                except subprocess.CalledProcessError:
                    archive_release = {"assets": []}
            else:
                archive_release = ensure_archive_release(tag)
            archive_assets = {a["name"]: a for a in archive_release.get("assets", [])}
            for platform, items in sorted(platforms.items()):
                manifest_name = canonical_name(platform, quarter)
                canonical = read_canonical_release(tag, platform, quarter, archive_assets)
                dirty = False
                for date, asset in sorted(items):
                    hot_sha = asset_sha256(asset)
                    existing_name = _find_archived_asset(archive_assets, date, platform, hot_sha)
                    if existing_name and date in canonical:
                        continue
                    # When GitHub omits the hot asset digest, skip re-downloading if this exact asset id was archived.
                    if not hot_sha and isinstance(canonical.get(date), dict):
                        rec = canonical[date]
                        if (asset.get("id") is not None and rec.get("hot_asset_id") == asset["id"]
                                and rec.get("asset") in archive_assets):
                            continue
                    if args.dry_run:
                        action = f"record {existing_name} in {manifest_name}" if existing_name else f"backfill {asset['name']} -> {tag}"
                        print(f"would {action}")
                        continue
                    sh("gh", "release", "download", TAG, "--repo", REPO, "--pattern", asset["name"], "--dir", tmp)
                    src = os.path.join(tmp, asset["name"])
                    digest = file_sha256(src)
                    if hot_sha and digest != hot_sha:
                        raise SystemExit(f"Downloaded {asset['name']} sha256 {digest} != release digest {hot_sha}")
                    with open(src, encoding="utf-8") as fh:
                        summary = json.load(fh)
                    chosen_name = existing_name or _find_archived_asset(archive_assets, date, platform, digest, tag=tag,
                                                                        tmp=tmp)
                    if not chosen_name:
                        chosen_name = legacy_archive_asset_name(date, platform, digest)
                        if chosen_name in archive_assets:
                            if _asset_or_downloaded_sha256(tag, archive_assets[chosen_name], tmp) != digest:
                                raise SystemExit(f"Legacy archive collision for {chosen_name}")
                        else:
                            dst = os.path.join(tmp, chosen_name)
                            shutil.copyfile(src, dst)
                            sh("gh", "release", "upload", tag, dst, "--repo", REPO)
                            archive_assets[chosen_name] = {"name": chosen_name, "digest": f"sha256:{digest}"}
                            uploaded += 1
                            print(f"backfilled {chosen_name} -> {tag} (sha256:{digest})")
                    if date not in canonical:
                        canonical[date] = _canonical_entry_for_asset(
                            chosen_name, digest, summary.get("sha"),
                            hot_asset_id=asset.get("id") if not hot_sha else None)
                        dirty = True
                    elif not hot_sha and asset.get("id") is not None and canonical[date].get(
                            "hot_asset_id") != asset["id"]:
                        canonical[date]["hot_asset_id"] = asset["id"]
                        dirty = True
                if dirty and not args.dry_run:
                    manifest_path = os.path.join(tmp, manifest_name)
                    with open(manifest_path, "w", encoding="utf-8") as fh:
                        json.dump(canonical, fh, indent=2, sort_keys=True)
                    sh("gh", "release", "upload", tag, manifest_path, "--repo", REPO, "--clobber")
                    updated += 1
                    print(f"updated {manifest_name} in {tag}")
    if not args.dry_run:
        print(f"backfilled {uploaded} legacy asset(s); updated {updated} canonical manifest(s)")


def prune(args):
    try:
        release = json.loads(sh("gh", "api", f"repos/{REPO}/releases/tags/{TAG}"))
    except subprocess.CalledProcessError:
        print(f"no {TAG} release yet; nothing to prune")
        return
    by_date = collections.defaultdict(list)
    for asset in release.get("assets", []):
        m = ASSET.match(asset["name"])
        if m:
            by_date[m.group(1)].append((m.group(2), asset))
    stale = sorted(by_date)[:-args.keep] if len(by_date) > args.keep else []
    if not stale:
        print(f"kept {min(len(by_date), args.keep)} night(s); pruned 0")
        return
    shard_cache = {}
    pruned, blocked = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        for date in stale:
            tag = archive_tag_for_date(date)
            if tag not in shard_cache:
                try:
                    shard = json.loads(sh("gh", "api", f"repos/{REPO}/releases/tags/{tag}"))
                    shard_cache[tag] = {a["name"]: a for a in shard.get("assets", [])}
                except subprocess.CalledProcessError:
                    shard_cache[tag] = None
            archive_assets = shard_cache[tag]
            for platform, asset in by_date[date]:
                if not archive_assets:
                    blocked.append(asset["name"])
                    continue
                hot_sha = _asset_or_downloaded_sha256(TAG, asset, tmp)
                if not _find_archived_asset(archive_assets, date, platform, hot_sha, tag=tag, tmp=tmp):
                    blocked.append(asset["name"])
                    continue
                sh("gh", "api", "-X", "DELETE", f"repos/{REPO}/releases/assets/{asset['id']}")
                print("pruned", asset["name"])
                pruned += 1
    if blocked:
        raise SystemExit(f"Refused to prune {len(blocked)} unverified asset(s): {', '.join(blocked)}")
    print(f"kept {min(len(by_date), args.keep)} night(s); pruned {pruned} asset(s) across {len(stale)} night(s)")


def read_summaries(directory):
    runs = collections.defaultdict(list)
    for name in sorted(os.listdir(directory)):
        if ASSET.match(name):
            with open(os.path.join(directory, name)) as fh:
                summary = json.load(fh)
            if summary.get("schema") == 2 and summary.get("branch", "main") == "main":
                summary.setdefault("machine", "unknown")
                runs[summary["platform"]].append(summary)
    return runs


def _validate_run(summary):
    """Check identifiers used in the dashboard's selectors, links and commit lookups."""
    if summary["platform"] not in PLATFORM_TARGET or not re.fullmatch(r"[0-9a-f]{7,40}", summary["sha"]):
        raise ValueError("invalid platform or commit")
    if not re.fullmatch(r"[0-9]{8}", summary["date"]):
        raise ValueError("expected YYYYMMDD")
    dt.datetime.strptime(summary["date"], "%Y%m%d")
    for op, result in summary["ops"].items():
        if not re.fullmatch(r"[a-zA-Z0-9_]+", op) or any(c["direction"] not in ("fwd", "bwd") for c in result["cases"]):
            raise ValueError("invalid operation or direction")


def download_push_summaries(directory):
    """Fetch the most recent published pushes without consuming the main release's asset budget."""
    releases = sh("gh", "api", "--paginate", f"repos/{REPO}/releases?per_page=100", "--jq",
                  '.[] | select(.tag_name | startswith("tlx-ops-push-")) | select(.assets | length > 0) | .tag_name')
    for tag in sorted(releases.splitlines(), reverse=True):
        if not re.fullmatch(r"tlx-ops-push-[0-9]+\.[0-9]+\.x-[0-9]{4}-[0-9]{2}", tag):
            continue
        sh("gh", "release", "download", tag, "--repo", REPO, "--pattern", "push.*.json", "--dir", directory)


def read_push_summaries(directory):
    """Keep the latest published attempt per GPU and run, including distinct pushes on the same day."""
    latest = {}
    for name in sorted(os.listdir(directory)):
        match = PUSH_ASSET.fullmatch(name)
        if not match:
            continue
        run_id, attempt, platform = match.groups()
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as fh:
                summary = json.load(fh)
            if (summary["schema"] != 2 or summary["platform"] != platform or type(summary["run_id"]) is not int
                    or type(summary["run_attempt"]) is not int or summary["run_id"] != int(run_id)
                    or summary["run_attempt"] != int(attempt)):
                raise ValueError("schema or push identity does not match the asset")
            _validate_run(summary)
            for result in summary["ops"].values():
                for case in result["cases"]:
                    if not (isinstance(case["key"], str) and isinstance(case["dtype"], str)
                            and isinstance(case["params"], dict) and isinstance(case["status"], str)
                            and isinstance(case.get("notes", []), list)
                            and all(isinstance(note, str) for note in case.get("notes", []))):
                        raise ValueError("invalid benchmark case")
            if not all(isinstance(field, str) for field in summary.get("governed") or []):
                raise ValueError("invalid benchmark environment")
            timing = summary.get("timing") or {}
            if summary.get("cache_flush", "unknown") not in ("read", "write", "unknown"):
                raise ValueError("invalid cache flush policy")
            if not isinstance(timing.get("latency_mode"),
                              (str, type(None))) or not isinstance(timing.get("replicates"), (int, type(None))):
                raise ValueError("invalid benchmark timing")
            if not any(c["status"] in MEASURED and _positive(c.get("tlx_tflops"))
                       for result in summary["ops"].values()
                       for c in result["cases"]):
                raise ValueError("no measured cases")
            branch = summary["branch"]
            if not re.fullmatch(r"release/[0-9]+\.[0-9]+\.x", branch) or not summary["ci"]["run"]:
                raise ValueError("expected a release branch and CI run")
            stamp = dt.datetime.fromisoformat(summary["timestamp"].replace("Z", "+00:00"))
            if stamp.utcoffset() != dt.timedelta(0) or stamp.strftime("%Y%m%d") != summary["date"]:
                raise ValueError("expected a UTC timestamp matching the run date")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            print(f"Ignoring invalid push summary {name}: {exc}", file=sys.stderr)
            continue
        key = platform, summary["run_id"]
        if key not in latest or summary["run_attempt"] > latest[key][1]["run_attempt"]:
            summary["timestamp"] = stamp.isoformat().replace("+00:00", "Z")
            latest[key] = stamp, summary
    pushes = {}
    for _, summary in sorted(latest.values(), key=lambda pair: (pair[0], pair[1]["run_id"])):
        pushes.setdefault(summary["branch"], {}).setdefault(summary["platform"], []).append(summary)
    return pushes


def read_archive(directory, *, all_attempts=False):
    by_platform = collections.defaultdict(lambda: collections.defaultdict(list))
    canonical_by_platform = collections.defaultdict(dict)
    for name in sorted(os.listdir(directory)):
        cm = re.fullmatch(r"canonical\.([a-z0-9]+)(?:\.\d{4}-q[1-4])?\.json", name)
        if cm:
            with open(os.path.join(directory, name), encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                canonical_by_platform[cm.group(1)].update(data)
            continue
        m = ARCHIVE_ASSET.match(name)
        if m:
            date, platform, run_id, attempt = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        else:
            lm = LEGACY_ARCHIVE_ASSET.match(name)
            if not lm:
                continue
            date, platform, run_id, attempt = lm.group(1), lm.group(2), 0, 0
        with open(os.path.join(directory, name), encoding="utf-8") as fh:
            summary = json.load(fh)
        if summary.get("schema") == 2:
            summary.setdefault("machine", "unknown")
            by_platform[platform][date].append((run_id, attempt, name, summary))
    if all_attempts:
        return {
            platform: [(date, run_id, attempt, summary)
                       for date in sorted(dates)
                       for run_id, attempt, _, summary in sorted(dates[date])]
            for platform, dates in by_platform.items()
        }
    runs = collections.defaultdict(list)
    for platform, dates in by_platform.items():
        canonical = canonical_by_platform[platform]
        for date in sorted(dates):
            entries = sorted(dates[date])
            wanted = (canonical.get(date) or {}).get("asset")
            chosen = next((s for _, _, n, s in entries if n == wanted), entries[-1][3])
            runs[platform].append(chosen)
    return runs


def read_annotations(directory):
    path = os.path.join(directory, ANNOTATIONS)
    try:
        with open(path, encoding="utf-8") as fh:
            annotations = json.load(fh)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read benchmark annotations from {path}: {exc}") from None
    if not isinstance(annotations, list):
        raise SystemExit(f"Invalid benchmark annotations in {path}: expected a JSON array")
    valid_issue = lambda number: type(number) is int and 0 < number < 2**53
    valid_date = lambda value: isinstance(value, str) and re.fullmatch(r"[0-9]{8}", value)
    for i, annotation in enumerate(annotations, 1):
        error = f"Invalid benchmark annotation {i} in {path}"
        if not isinstance(annotation, dict) or not valid_date(annotation.get("date")):
            raise SystemExit(f"{error}: expected a benchmark date (YYYYMMDD)")
        if not isinstance(annotation.get("title"), str) or not annotation["title"].strip():
            raise SystemExit(f"{error}: expected a title")
        if annotation.get("source") == "ci":
            raise SystemExit(f"{error}: CI annotations are generated, not curated")
        for field in ("platform", "op", "direction", "label"):
            if field in annotation and (not isinstance(annotation[field], str) or not annotation[field].strip()):
                raise SystemExit(f"{error}: {field} must be a nonempty string when specified")
        event_type = annotation.get("type", "info")
        if event_type not in ("info", "culprit", "recovery"):
            raise SystemExit(f"{error}: expected info, culprit or recovery")
        if event_type == "culprit" and not any(valid_issue(annotation.get(k)) for k in ("pr", "upstream_pr")):
            raise SystemExit(f"{error}: a confirmed culprit requires a PR")
        if event_type != "info" and (annotation.get("baseline_break") or annotation.get("kind") == "measurement"
                                     or annotation.get("role") == "boundary"):
            raise SystemExit(f"{error}: measurement changes and unresolved boundaries are info events")
        if not isinstance(annotation.get("branch", "main"), str) or not re.fullmatch(
                r"main|release/[0-9]+\.[0-9]+\.x", annotation.get("branch", "main")):
            raise SystemExit(f"{error}: invalid benchmark branch")
        dates = annotation.get("date_by_platform", {})
        if not isinstance(dates, dict) or not all(valid_date(date) for date in dates.values()):
            raise SystemExit(f"{error}: expected platform dates in YYYYMMDD format")
        notes = annotation.get("op_notes", [])
        if not isinstance(notes, list) or not all(
                isinstance(note, dict) and all(
                    isinstance(note.get(key), str) and note[key].strip()
                    for key in ("platform", "op", "detail"))
                for note in notes):
            raise SystemExit(f"{error}: op_notes require platform, op, and detail")
        for source in (annotation, *notes):
            if "case_keys" in source:
                keys = source["case_keys"]
                if not source.get("op") or not isinstance(keys, list) or not keys or not all(
                        isinstance(key, str) and key for key in keys):
                    raise SystemExit(f"{error}: case_keys requires an op and nonempty keys")
            issues = source.get("issues", [])
            if not isinstance(issues, list) or not all(valid_issue(n) for n in issues):
                raise SystemExit(f"{error}: expected a list of positive issue numbers")
            for field in ("pr", "upstream_pr"):
                if source.get(field) is not None and not valid_issue(source[field]):
                    raise SystemExit(f"{error}: expected a positive PR number")
    return annotations


@contextmanager
def _summary_directory(source=None):
    """Read all assets from one snapshot, whether local or downloaded."""
    if source:
        yield source
        return
    with tempfile.TemporaryDirectory() as tmp:
        try:
            sh("gh", "release", "download", TAG, "--repo", REPO, "--pattern", "*.json", "--dir", tmp)
        except subprocess.CalledProcessError as exc:
            if "release not found" in exc.stderr:
                print(f"no {TAG} release to render", file=sys.stderr)
                yield None
                return
            # Any other failure, such as an HTTP 500 on one asset, fails the step so the last good page stays up.
            sys.exit(f"downloading the {TAG} release failed: {exc.stderr.strip()}")
        yield tmp


def load_summaries(*, with_annotations=False):
    """Main summaries and optional annotations from the release. Empty if there is no release yet."""
    with _summary_directory() as directory:
        if not directory:
            return ({}, []) if with_annotations else {}
        runs = read_summaries(directory)
        return (runs, read_annotations(directory)) if with_annotations else runs


def commits(a, b):
    """Commits in the wheel range a..b with the files each touches; None if the checkout lacks that history."""
    try:
        out = subprocess.run(["git", "log", "--format=%x00%h\t%s", "--name-only", "--no-renames", f"{a}..{b}"],
                             capture_output=True, text=True, check=True, cwd=REPO_ROOT).stdout
    except (subprocess.CalledProcessError, OSError):
        return None
    found = []
    for chunk in out.split("\x00")[1:]:
        lines = [line for line in chunk.strip().split("\n") if line]
        sha, subject = lines[0].split("\t", 1)
        pr = re.search(r"\(#(\d+)\)\s*$", subject)
        found.append({
            "sha": sha, "title": re.sub(r"\s*\(#\d+\)\s*$", "", subject), "pr": int(pr.group(1)) if pr else None,
            "files": lines[1:]
        })
    return found


@functools.lru_cache(None)
def kernel_modules():
    """Index the checkout's dispatch targets without importing kernel code on the CI runner."""
    # norm_fwd is generated from module tables rather than a literal OpSpec.
    paths = {("norm_fwd", arch): f"norm/{module}.py"
             for arch, module in (("sm90", "sm100"), ("sm100", "sm100"), ("gfx950", "gfx950"))}
    with open(os.path.join(REPO_ROOT, "third_party/tlx/ops/_catalog.py")) as fh:
        tree = ast.parse(fh.read())
    prefix = "triton.tlx.ops.kernels."
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "OpSpec":
            continue
        args = {k.arg: k.value.value for k in call.keywords if isinstance(k.value, ast.Constant)}
        module = args.get("impl", "").split(":")[0]
        if module.startswith(prefix) and "op" in args and "arch" in args:
            paths[args["op"], args["arch"]] = module.removeprefix(prefix).replace(".", "/") + ".py"
    return paths, set(paths.values())


def file_rank(path, op, platform):
    """How directly `path` bears on `op` on `platform` (1 = its kernel); None if it cannot affect it."""
    arch, backend = PLATFORM_TARGET.get(platform, ("", ""))
    name = path.rsplit("/", 1)[-1]
    kernel = re.match(r"third_party/tlx/ops/kernels/(.+)/[^/]+$", path)
    if kernel:
        targets, implementations = kernel_modules()
        target = targets.get((op, arch))
        directory = kernel.group(1)
        relative = f"{directory}/{name}"
        if relative == target or relative in SHARED_KERNELS.get((op, arch), ()):
            return 1
        if target:
            matches_dir = directory == target.rsplit("/", 1)[0]
        else:
            matches_dir = directory.removeprefix("fused/") == KERNEL_DIR.get(op, op)
        if not matches_dir or relative in implementations:
            return None
        if relative in SHAPE_OWNERS and SHAPE_OWNERS[relative] != op:
            return None
        if directory == "moe" and name != "__init__.py" and ("routing" in name) != (op == "moe_routing"):
            return None
        arch_tags = ARCH_TAG.findall(name)
        if arch_tags and arch not in arch_tags:
            return None
        return 2 if "shape" in name else 1
    if path == "third_party/tlx/ops/kernels/_shape_suites.py":
        return 2
    if path in DISPATCH:
        return 3
    if path.startswith("python/test/tlx_benchmark/"):
        script = BENCH_SCRIPT.get(op, {"norm_fwd": "bench_norm.py", "paged_attention_decode":
                                       "bench_paged_decode.py"}.get(op, f"bench_{op}.py"))
        harness = path.startswith("python/test/tlx_benchmark/_harness/") or name in (script, "conftest.py",
                                                                                     "test_ops_perf.py")
        return 4 if harness else None
    if path.startswith(("third_party/nvidia/", "third_party/amd/")):
        return 5 if path.startswith(backend) else None
    if path.startswith(("lib/", "include/", "python/src/", "python/triton/compiler", "python/triton/language",
                        "python/triton/runtime")):
        return 6
    if path.startswith(("third_party/tlx/language", "third_party/tlx/dialect")):
        return 7
    return None


def suspect_rank(files, op, platform):
    kernels = [f for f in files if f.startswith("third_party/tlx/ops/kernels/")]
    if kernels and not any(file_rank(f, op, platform) for f in kernels):
        files = [f for f in files if f != "third_party/tlx/ops/_catalog.py"]
    return min((rank for f in files if (rank := file_rank(f, op, platform))), default=None)


def suspects(found, op, platform, signature):
    """Rank matching commits, promoting dispatch and harness changes for host signatures."""
    ranked = []
    for c in found:
        best = suspect_rank(c["files"], op, platform)
        if best:
            key = best - 3.5 if signature == "host" and best in (3, 4) else best
            ranked.append((key, {"sha": c["sha"], "title": c["title"], "pr": c["pr"], "area": AREA[best]}))
    return [c for _, c in sorted(ranked, key=lambda kc: kc[0])]


def upstream_bundle(subject, body):
    """A bundle is one commit, even when it picks dozens of upstream changes."""
    if "[Cherry-pick][BUNDLE]" in subject:
        picked = re.search(r"^Picked \((\d+)\):$", body, re.MULTILINE)
        if picked:
            return int(picked[1])
    return None


def investigation_data(branches):
    """One commit graph for arbitrary run pairs. Store paths as per-operation ranks, not repeated file lists."""
    platforms = collections.defaultdict(set)
    revisions = set()
    for branch in branches.values():
        for gpu, data in branch.items():
            platforms[gpu].update(key.split()[0] for key in data["keys"])
            revisions.update(r["sha"] for r in data["runs"])
    if not revisions:
        return {}

    def git(*args, stdin=None):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, errors="replace",
                              input=stdin, check=True).stdout

    try:
        names = sorted(revisions)
        resolved = git("cat-file", "--batch-check=%(objectname) %(objecttype)", stdin="\n".join(names) + "\n")
        tips = {name: line.split()[0] for name, line in zip(names, resolved.splitlines()) if line.endswith(" commit")}
        if not tips:
            return {}
        unique = sorted(set(tips.values()))
        base = git("merge-base", "--octopus", *unique).strip() if len(unique) > 1 else unique[0]
        log = git("log", "--topo-order", "--format=%x00%H%x09%P%x09%s%x1e%b%x1f", "--name-only", "--no-renames",
                  *unique, "^" + base, "--")
    except (OSError, subprocess.CalledProcessError):
        return {}
    manifests = {f"cmake/{name}-info.json" for name in LLVM_PINS}
    pin_cache = {}

    def active_pins(sha):
        if sha not in pin_cache:
            try:
                files = set(git("ls-tree", "--name-only", sha, "--", *sorted(manifests)).splitlines())
            except (OSError, subprocess.CalledProcessError):
                return {"llvm": None, "amd-llvm": None}
            prefix = "meta-" if "cmake/meta-llvm-info.json" in files else ""
            values = {}
            for component in ("llvm", "amd-llvm"):
                name = prefix + component
                if f"cmake/{name}-info.json" in files:
                    value = llvm_pin(sha, name, full=True)
                    values[component] = (name, value) if value else None
            pin_cache[sha] = values
        return pin_cache[sha]

    commits_by_sha = {}
    for chunk in log.split("\x00")[1:]:
        first, rest = chunk.split("\x1f", 1)
        header, body = first.split("\x1e", 1)
        sha, parents, title = header.split("\t", 2)
        files = rest.strip().splitlines()
        pr = re.search(r"\(#(\d+)\)\s*$", title)
        ranks = {}
        for gpu, ops in platforms.items():
            for op in sorted(ops):
                rank = suspect_rank(files, op, gpu.lower())
                if rank:
                    ranks[f"{gpu}/{op}"] = rank
        commits_by_sha[sha] = {
            "parents": parents.split(), "title": title[:pr.start()].strip() if pr else title, "pr":
            int(pr[1]) if pr else None, "ranks": ranks
        }
        row = commits_by_sha[sha]
        if picked := upstream_bundle(title, body):
            row["bundle"] = picked
        if row["parents"] and manifests.intersection(files):
            old = active_pins(row["parents"][0])
            new = active_pins(sha)
            unknown = {k for pins in (old, new) for k, value in pins.items() if value is None}
            if unknown:
                row["unknownPins"] = sorted(unknown)
            row["pinChanges"] = sorted(k for k in (old.keys() | new.keys()) - unknown if old.get(k) != new.get(k))
    commits_by_sha[base] = {"parents": [], "ranks": {}}
    pins = {}
    for sha in unique:
        try:
            manifests = git("ls-tree", "--name-only", sha, "--",
                            *[f"cmake/{name}-info.json" for name in LLVM_PINS]).splitlines()
        except (OSError, subprocess.CalledProcessError):
            continue
        pins[sha] = {name: llvm_pin(sha, name) for name in LLVM_PINS if f"cmake/{name}-info.json" in manifests}
    return {"tips": tips, "commits": commits_by_sha, "pins": pins, "areas": AREA}


def numa(night):
    return next((g for g in night.get("governed") or [] if g.startswith("NUMA")), None)


def env_changes(a, b):
    """What differs between two nights' environments, as {field, from, to}."""
    changes = [{"field": label, "from": a.get(f), "to": b.get(f)}
               for f, label in (("gpu", "GPU"), ("driver", "driver"), ("torch", "torch"), ("runtime", "runtime"))
               if a.get(f) != b.get(f)]
    governed = [[g for g in n.get("governed") or [] if not g.startswith("NUMA")] for n in (a, b)]
    if governed[0] != governed[1]:
        changes.append({
            "field": "clocks", "from": " · ".join(governed[0]) or "unlocked", "to": " · ".join(governed[1])
            or "unlocked"
        })
    if numa(a) != numa(b):
        changes.append({"field": "NUMA", "from": numa(a), "to": numa(b)})
    if a.get("timing") != b.get("timing"):
        changes.append({"field": "timing", "from": json.dumps(a.get("timing")), "to": json.dumps(b.get("timing"))})
    if cache_flush(a) != cache_flush(b):
        changes.append({"field": "L2 flush", "from": cache_flush(a), "to": cache_flush(b)})
    return changes


def llvm_pin(sha, name, *, full=False):
    try:
        out = subprocess.run(["git", "show", f"{sha}:cmake/{name}-info.json"], capture_output=True, text=True,
                             check=True, cwd=REPO_ROOT).stdout
        info = json.loads(out)
        pin = info["llvm_hash"]
        return f"{pin if full else pin[:8]}-{info['build_number']}"
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError):
        return None


def llvm_changes(a, b):
    """LLVM pins (cmake/*llvm-info.json) that differ between two nights' commits, as {field, from, to}."""
    pins = ((name, llvm_pin(a["sha"], name), llvm_pin(b["sha"], name)) for name in LLVM_PINS)
    return [{"field": f"{name} pin", "from": x or "none", "to": y or "none"} for name, x, y in pins if x != y]


def wheel_commits(before, after):
    if not all(re.fullmatch(r"[a-f0-9]{7,40}", sha) for sha in (before, after)):
        return []
    try:
        subprocess.run(["git", "merge-base", "--is-ancestor", before, after], check=True, capture_output=True,
                       cwd=REPO_ROOT)
        out = subprocess.run(
            ["git", "log", "--first-parent", "--format=%x00%H%x09%s%x1e%b%x1f", "--name-only", f"{before}..{after}"],
            check=True, capture_output=True, text=True, cwd=REPO_ROOT).stdout
    except (subprocess.CalledProcessError, OSError):
        return []
    rows = []
    for chunk in out.split("\x00")[1:]:
        header, files = chunk.split("\x1f", 1)
        revision, body = header.split("\x1e", 1)
        sha, subject = revision.split("\t", 1)
        rows.append((sha, subject, body, set(files.split())))
    return rows


def ci_annotations(runs):
    """Record toolchain changes between measured wheel revisions, without inferring a performance effect."""
    result = {}
    pin_cache = {}
    tree_cache = {}
    commit_cache = {}
    manifests = {name: f"cmake/{name}-info.json" for name in LLVM_PINS}

    def pin(sha, manifest):
        k = sha, manifest
        if k not in pin_cache:
            pin_cache[k] = llvm_pin(sha, manifest, full=True)
        return pin_cache[k]

    def present(sha):
        if sha not in tree_cache:
            try:
                out = subprocess.run(["git", "ls-tree", "--name-only", sha, "--", *manifests.values()], check=True,
                                     capture_output=True, text=True, cwd=REPO_ROOT).stdout
            except (subprocess.CalledProcessError, OSError):
                out = ""
            tree_cache[sha] = {name for name, path in manifests.items() if path in out.splitlines()}
        return tree_cache[sha]

    def pins(sha, platform):
        names = present(sha)
        core = "meta-llvm" if "meta-llvm" in names else "llvm"
        out = [("Core LLVM", core, pin(sha, core))]
        if platform == "mi350":
            amd = "meta-amd-llvm" if core == "meta-llvm" else "amd-llvm"
            out.append(("AMD codegen LLVM", amd, pin(sha, amd) if amd in names else None))
        return out

    def record(key, platform, date, **fields):
        row = result.setdefault(key, {"source": "ci", "date": date, "date_by_platform": {}, **fields})
        row["date"] = min(row["date"], date)
        row["date_by_platform"].setdefault(platform, date)

    for platform, nights in sorted(runs.items()):
        measured = [
            night for night in sorted(nights, key=lambda n: n["date"])
            if any(c["status"] in MEASURED and c.get("tlx_tflops") for op in night["ops"].values() for c in op["cases"])
        ]
        for before, after in zip(measured, measured[1:]):
            a, b = before.get("sha", ""), after.get("sha", "")
            if a == b:
                continue
            if (a, b) not in commit_cache:
                commit_cache[a, b] = wheel_commits(a, b)
            changes = commit_cache[a, b]
            if not changes:
                continue
            date = after["date"]
            for sha, subject, body, _ in changes:
                if picked := upstream_bundle(subject, body):
                    pr = re.search(r"\(#(\d+)\)\s*$", subject)
                    record(("upstream", sha), platform, date, kind="upstream", title="Upstream Triton bundle",
                           label="BUNDLE", commit=sha, pr=int(pr.group(1)) if pr else None,
                           detail=f"The measured wheel includes a bundle of {picked} upstream changes.")
            previous_pins, current_pins = pins(a, platform), pins(b, platform)
            for (component, old_file, old_pin), (_, new_file, new_pin) in zip(previous_pins, current_pins):
                if not old_pin or not new_pin or (old_file, old_pin) == (new_file, new_pin):
                    continue
                source = next(((sha, subject) for sha, subject, _, files in changes if manifests[new_file] in files
                               and pin(sha, new_file) == new_pin and pin(f"{sha}^1", new_file) != new_pin), None)
                if not source:
                    continue
                sha, subject = source
                pr = re.search(r"\(#(\d+)\)\s*$", subject)
                record(
                    ("llvm", component, sha, old_pin, new_pin), platform, date, kind="llvm", label="LLVM",
                    title=f"{component} pin changed", commit=sha, pr=int(pr.group(1)) if pr else None, detail=
                    f"The repository pin at the measured wheel commits changed from {old_pin} ({old_file}) to {new_pin} ({new_file})."
                )
    return list(result.values())


def latency_us(case):
    """One call's time from its throughput, where the op's FLOPs are known from its inputs.

    The harness times whole calls, so this includes launch and host overhead, not only the kernel.
    """
    p = case["params"]
    if case["key"].startswith("mm/") and case.get("tlx_tflops"):
        return 2 * int(p["M"]) * int(p["N"]) * int(p["K"]) / case["tlx_tflops"] / 1e6
    return None


def signature(rows):
    """'host' when the changed cases moved by a similar number of µs, 'kernel' when by a similar %."""
    us = [r["dus"] for r in rows if r["dus"] is not None]
    if len(us) < 3:
        return None, None

    def spread(v):
        mid = statistics.median(v)
        return statistics.median(abs(x - mid) for x in v) / abs(mid) if mid else float("inf")

    return ("host" if spread(us) < spread([r["dt"] for r in rows]) else "kernel"), round(statistics.median(us), 2)


MAX_AGE_DAYS = 14
CV_NOTE = re.compile(r"\bCV\b.*\bover\b.*\blimit\b")


def day(date):
    return dt.datetime.strptime(date, "%Y%m%d").date()


def valid(case):
    value = case.get("tlx_tflops")
    return case["status"] in MEASURED and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def reliable(case):
    return valid(case) and case["status"] != "noisy" and not any(CV_NOTE.search(n) for n in case.get("notes", []))


def regime(night):
    timing = night.get("timing") or {}
    return timing.get("latency_mode"), timing.get("replicates")


def comparable(a, b, op):
    return (a["platform"] == b["platform"] and regime(a) == regime(b) and cache_flush(a) == cache_flush(b)
            and a["ops"].get(op, {}).get("space") == b["ops"].get(op, {}).get("space") and 0 <
            (day(b["date"]) - day(a["date"])).days <= MAX_AGE_DAYS)


def change_kind(ratio):
    # A geometric mean at the threshold can round one float toward 1.
    if ratio >= math.nextafter(1 + EVENT_THRESHOLD, 1):
        return "lift"
    if ratio <= math.nextafter(1 - EVENT_THRESHOLD, 1):
        return "regression"
    return None


def events(nights):
    """Per night (oldest first): what changed since the night before, in the environment, the suite and perf.

    A perf event is a case whose TLX TFLOP/s moved at least EVENT_THRESHOLD
    and was still that far off the night after; on the latest night, or when
    the night after has no results for the op, that check cannot run, so its
    events are marked unconfirmed.
    """
    platform = nights[-1]["platform"]
    cases = [{name: {c["key"]: c for c in op["cases"]} for name, op in n["ops"].items()} for n in nights]
    timed = lambda c: bool(c and c["status"] in MEASURED and c.get("tlx_tflops"))
    out = []
    for i, night in enumerate(nights):
        entry = {
            "date": night["date"], "numa": numa(night), "driver": night.get("driver"), "torch": night.get("torch"),
            "env": [], "suite": {}, "perf": {}, "breaks": []
        }
        out.append(entry)
        if not i:
            continue
        before = nights[i - 1]
        found = commits(before["sha"], night["sha"])
        entry.update(prev=before["date"], range=f"{before['sha'][:9]}..{night['sha'][:9]}",
                     commits=None if found is None else len(found),
                     env=env_changes(before, night) + llvm_changes(before, night),
                     compare=f"https://github.com/{REPO}/compare/{before['sha'][:12]}...{night['sha'][:12]}")
        for op in sorted(cases[i - 1].keys() | cases[i].keys()):
            a, b = cases[i - 1].get(op, {}), cases[i].get(op, {})
            # No next night, or one without this op at all, cannot confirm a change: it stays unconfirmed.
            nxt = (cases[i + 1].get(op) or None) if i + 1 < len(nights) else None
            both = a.keys() & b.keys()
            suite = {
                "added": len(b.keys() - a.keys()), "removed": len(a.keys() - b.keys()), "broke":
                sum(timed(a[k]) and not timed(b[k]) for k in both), "fixed":
                sum(not timed(a[k]) and timed(b[k]) for k in both), "new": not a, "gone": not b, "total": len(b)
            }
            if suite["added"] or suite["removed"] or suite["broke"] or suite["fixed"]:
                entry["suite"][op] = suite
            if not both:
                entry["breaks"].append(op)
            if not comparable(before, night, op):
                continue
            if nxt and not comparable(night, nights[i + 1], op):
                nxt = None
            slower, faster = [], []
            for k in both:
                x, y = a[k], b[k]
                z = nxt.get(k) if nxt is not None else None
                if not (reliable(x) and reliable(y)) or nxt is not None and not (z and reliable(z)):
                    continue
                ratio = y["tlx_tflops"] / x["tlx_tflops"]
                kind = change_kind(ratio)
                if not kind or z is not None and change_kind(z["tlx_tflops"] / x["tlx_tflops"]) != kind:
                    continue
                lx, ly = latency_us(x), latency_us(y)
                row = {
                    "key": k.split("/", 2)[-1], "base": round(x["tlx_tflops"], 2), "now": round(y["tlx_tflops"], 2),
                    "next": None if z is None else round(z["tlx_tflops"], 2), "dt": round(ratio - 1, 4), "us":
                    None if lx is None else round(lx, 1), "us_now": None if ly is None else round(ly, 1), "dus":
                    None if lx is None else round(ly - lx, 2)
                }
                (slower if kind == "regression" else faster).append(row)
            if not (slower or faster):
                continue
            slower.sort(key=lambda r: r["dt"])
            faster.sort(key=lambda r: -r["dt"])
            sig, median_dus = signature(slower if len(slower) >= len(faster) else faster)
            ranked = suspects(found or [], op, platform, sig)
            entry["perf"][op] = {
                "slower": slower[:EVENT_ROWS], "faster": faster[:EVENT_ROWS], "n_slower": len(slower), "n_faster":
                len(faster), "signature": sig, "median_dus": median_dus, "unconfirmed": nxt is None, "compared":
                sum(timed(a[k]) and timed(b[k])
                    for k in both), "suspects": ranked[:EVENT_SUSPECTS], "more": max(0,
                                                                                     len(ranked) - EVENT_SUSPECTS)
            }
    return out


EPISODE_RECOVERY = 0.05


def case_episodes(series, contexts):
    records, healthy = [], []
    active = pending = lifted = recovery = context = None

    def clean_value(case):
        return case["tlx_tflops"] if case and reliable(case) else None

    def update(row, i, value):
        row.update(last=i, value=value, worst=min(row["worst"], value / row["baseline"]),
                   peak=max(row["peak"], value / row["baseline"]))

    def begin(kind, i, baseline, base, value, confirmed=None):
        ratio = value / baseline
        return {
            "kind": kind, "start": i, "base": base, "baseline": baseline, "confirmed": confirmed, "recovered": None,
            "last": i, "value": value, "worst": ratio, "peak": ratio, "end": None, "context_changed": False
        }

    def close_lift(i):
        if lifted is not None:
            samples = [(j, clean_value(c))
                       for j, c in enumerate(series[lifted["start"]:i + 1], lifted["start"])
                       if clean_value(c) is not None]
            lifted.update(end=i, last=samples[-1][0], value=samples[-1][1],
                          worst=min(v for _, v in samples) / lifted["baseline"],
                          peak=max(v for _, v in samples) / lifted["baseline"])

    for i, case in enumerate(series):
        if context is not None and contexts[i] != context:
            if active is not None:
                active["context_changed"] = True
            if lifted is not None:
                close_lift(i - 1)
                lifted["context_changed"] = True
            active = pending = lifted = recovery = None
            healthy = []
        context = contexts[i]
        value = clean_value(case)
        if value is None:
            pending = recovery = None
            continue
        if active is not None:
            update(active, i, value)
            ratio = value / active["baseline"]
            if ratio >= 1 - EPISODE_RECOVERY:
                if recovery is not None and recovery[0] == i - 1:
                    first, first_value = recovery
                    active.update(recovered=first, end=first)
                    if min(value, first_value) / active["baseline"] >= 1 + EVENT_THRESHOLD:
                        lifted = begin("lift", first, active["baseline"], active["base"], first_value, i)
                        update(lifted, i, value)
                        records.append(lifted)
                        healthy = [(first, first_value), (i, value)]
                    else:
                        healthy = [(active["base"], active["baseline"])] * 3
                        if value / active["baseline"] >= 1 + EVENT_THRESHOLD:
                            pending = ("lift", i, active["baseline"], active["base"], value)
                    active = recovery = None
                else:
                    recovery = (i, value)
            else:
                recovery = None
            continue
        if not healthy:
            healthy.append((i, value))
            continue
        if lifted is not None:
            update(lifted, i, value)
        baseline = statistics.median(v for _, v in healthy)
        if pending is not None:
            kind, start, old_base, base_index, first_value = pending
            ratio = value / old_base
            if change_kind(ratio) == kind:
                close_lift(start - 1)
                row = begin(kind, start, old_base, base_index, first_value, i)
                update(row, i, value)
                records.append(row)
                lifted = None
                if kind == "regression":
                    active = row
                else:
                    lifted = row
                    healthy = [(start, first_value), (i, value)]
                pending = None
                continue
            pending = None
        ratio = value / baseline
        kind = change_kind(ratio)
        if kind:
            pending = (kind, i, baseline, healthy[-1][0], value)
        else:
            if len(healthy) < 3:
                healthy.append((i, value))
    if pending is not None:
        kind, start, baseline, base, value = pending
        records.append(begin(kind, start, baseline, base, value))
    return records


def episodes(nights, catalog=None):
    contexts = {}
    streams = {}
    for i, night in enumerate(nights):
        for op, data in night["ops"].items():
            for case in data["cases"]:
                key = (op, case.get("direction", ""), case["key"])
                if key not in streams:
                    streams[key] = [None] * len(nights)
                streams[key][i] = case
    groups = {}
    for (op, direction, key), series in streams.items():
        if op not in contexts:
            contexts[op] = []
            segment = 0
            for i, n in enumerate(nights):
                if i and not comparable(nights[i - 1], n, op):
                    segment += 1
                clocks = [g for g in n.get("governed") or [] if not g.startswith("NUMA")]
                contexts[op].append((segment, clocks, n.get("gpu"), n.get("driver"), n.get("torch"), n.get("runtime")))
        for row in case_episodes(series, contexts[op]):
            kind, start = row.pop("kind"), row.pop("start")
            group = groups.setdefault((op, direction, kind, start),
                                      {"op": op, "direction": direction, "kind": kind, "start": start, "rows": []})
            group["rows"].append({"case": catalog[op][key] if catalog is not None else key, **row})
    return sorted(groups.values(), key=lambda g: (g["start"], g["op"], g["direction"], g["kind"]))


def overview_data(runs):
    platforms = []
    positive = lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x > 0
    for platform, nights in sorted(runs.items()):
        latest = max(nights, key=lambda n: n["date"])
        rows = []
        for name, op in sorted(latest["ops"].items()):
            groups = collections.defaultdict(list)
            for case in op["cases"]:
                groups[case["direction"]].append(case)
            for direction, cases in sorted(groups.items()) if groups else [("", [])]:
                compared = [
                    c for c in cases if op.get("ref") and c["status"] in MEASURED and all(
                        positive(c.get(k)) for k in ("speedup", "tlx_tflops", "ref_tflops"))
                ]
                rows.append({
                    "op":
                    name, "direction":
                    direction, "reference":
                    op.get("ref"), "cases":
                    len(cases), "compared":
                    len(compared), "errors":
                    sum(c["status"] == "error" for c in cases), "noisy":
                    sum(c["status"] == "noisy" for c in compared), "speedup":
                    math.exp(math.fsum(math.log(c["speedup"]) for c in compared) / len(compared)) if compared else None,
                    "reason":
                    op.get("reason")
                })
        platforms.append({
            "platform": platform, "date": latest["date"], "version": latest.get("version"), "sha": latest["sha"], "ci":
            latest.get("ci"), "source":
            f"https://github.com/{REPO}/releases/download/{TAG}/{latest['date']}.{platform}.json", "rows": rows
        })
    return platforms


def overview_svg(platforms):
    row_height, header_height = 38, 84
    height = max(140, 86 + sum(header_height + row_height * len(p["rows"]) for p in platforms))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Latest published TLX benchmark comparisons</title>',
        '<desc id="desc">Geometric mean speedup for each operation and direction on each platform. Compared cases exclude errors and missing references. Noisy measurements are included. Dashed line is reference parity.</desc>',
        f'<rect width="1080" height="{height}" fill="#fff"/>',
        '<style>text{font-family:system-ui,sans-serif;fill:#374151;font-size:12px}.heading{font-size:16px;font-weight:600}.value{font-weight:600;fill:#6d28d9}</style>'
    ]

    def text(x, y, value, cls="", title=None):
        tip = f"<title>{html.escape(title)}</title>" if title else ""
        parts.append(f'<text x="{x}" y="{y}" class="{cls}">{tip}{html.escape(str(value))}</text>')

    def label(value, limit):
        return value if len(value) <= limit else value[:limit - 1] + "…"

    max_speedup = max([1.0] + [r["speedup"] for p in platforms for r in p["rows"] if r["speedup"] is not None]) * 1.05
    bar_x, bar_width = 788, 218
    parity_x = bar_x + bar_width / max_speedup
    text(20, 28, "TLX operation performance", "heading")
    text(20, 51, "Geomean of measured per-case speedups. Compared / cases excludes errors and missing references.")
    text(
        20, 71,
        "Noisy measurements are included. Each platform uses its latest published night, with no historical fallback.")
    y = 86
    for p in platforms:
        date = p["date"]
        text(20, y + 23, f"{p['platform'].upper()} · {date[:4]}-{date[4:6]}-{date[6:]}", "heading")
        tests = f" · TLX tests {p['ci']['tlx_test']}" if p.get("ci") else ""
        text(340, y + 23, f"{p['version'] or ''} · {p['sha'][:12]}{tests}")
        for x, heading in [(20, "Operation / direction"), (300, "Reference"), (650, "Compared / cases"),
                           (788, "Geomean speedup")]:
            text(x, y + 51, heading)
        y += header_height
        for row in p["rows"]:
            parts.append(f'<path d="M20 {y - 17} H1060" stroke="#e5e7eb"/>')
            operation = " ".join(filter(None, [row["op"], row["direction"]]))
            text(20, y + 5, label(operation, 36), title=operation)
            reference = row["reference"] or "No reference"
            text(300, y + 5, label(reference, 43), title=reference)
            text(650, y + 5, f"{row['compared']} / {row['cases']}",
                 title=f"{row['errors']} errors; {row['noisy']} noisy comparisons")
            if row["speedup"] is not None:
                width = bar_width * row["speedup"] / max_speedup
                parts.append(f'<rect x="{bar_x}" y="{y - 11}" width="{bar_width}" height="20" rx="4" fill="#f3effc"/>')
                parts.append(f'<rect x="{bar_x}" y="{y - 11}" width="{width:.3f}" height="20" rx="4" fill="#6d28d9"/>')
                parts.append(f'<path d="M{parity_x:.3f} {y - 14} V{y + 12}" stroke="#374151" stroke-dasharray="2 3"/>')
                text(1018, y + 5, f"{row['speedup']:.2f}×", "value")
            else:
                reason = row["reason"] or ("No reference" if not row["reference"] else "No valid comparisons")
                text(788, y + 5, label(reason, 36), title=reason)
            y += row_height
    if not platforms:
        text(20, 109, "No published benchmark results.")
    parts.append("</svg>")
    return "\n".join(parts)


def _input_name(op, raw, attrs):
    """Use the benchmark's shape and distinguishing options for the input picker."""
    norm = attrs.get("input", "").split(":")
    causal = "causal" if attrs.get("causal") == "True" else "noncausal"
    tags = []
    if op == "norm_fwd" and len(norm) == 6:
        variant, kind, shape, mode, quant, jagged = norm
        attrs["Function"] = {"layer": "LayerNorm", "rms": "RMSNorm", "softmax": "Softmax"}.get(kind, kind)
        attrs["Shape"] = shape.replace("x", " × ")
        name = f"{attrs['Function']} {attrs['Shape']}"
        tags = [
            x.replace("_", " ")
            for x in (variant, mode, quant, jagged)
            if x not in ("plain", "softmax", "default", "q1", "j0")
        ]
    elif {"M", "N", "K"} <= attrs.keys():
        name = " × ".join(attrs[k] for k in ("M", "N", "K"))
        if "sf_layout" in attrs:
            tags.append(attrs["sf_layout"])
    elif op == "mla_window_attn" and "seqs" in attrs:
        name = f"{raw.split('x')[0]} tokens · {attrs['seqs']} sequences"
    elif {"N_CTX", "Z", "H", "HEAD_DIM", "causal"} <= attrs.keys():
        name = f"B{attrs['Z']} H{attrs['H']} D{attrs['HEAD_DIM']} · {attrs['N_CTX']} tokens · {causal}"
    elif {"SEQLEN", "B", "H", "HEAD_DIM"} <= attrs.keys():
        name = f"B{attrs['B']} H{attrs['H']} D{attrs['HEAD_DIM']} · length {attrs['SEQLEN']}"
        if "causal" in attrs:
            tags.append(causal)
    elif {"model", "act"} <= attrs.keys():
        name = f"{attrs['model']} · {attrs['act']}"
    else:
        shape = re.match(r"\d+(?:x\d+)*(?=x|$)", raw)
        name = shape[0].replace("x", " × ") if shape else raw
        tags = [attrs[k] for k in ("boundary", "layout", "flags", "ragged") if attrs.get(k)]
    return " · ".join([name, *tags, attrs["dtype"].upper()])


def _case_catalog(series):
    """Assign each input one index across all branches of this GPU, even if it disappeared on main."""
    keys = {}
    indices = collections.defaultdict(dict)
    for summaries in series.values():
        for summary in summaries:
            for op, result in summary["ops"].items():
                for case in result["cases"]:
                    label = f"{op} {case['direction']}"
                    index = indices[label]
                    identity = case["dtype"], case["key"]
                    if identity in index:
                        continue
                    j = index[identity] = str(len(index))
                    meta = keys.setdefault(
                        label,
                        {"ref": result.get("ref") or "", "names": {}, "attrs": {}, "original": {}, "caseKeys": {}})
                    raw = case["key"].removesuffix("/bwd").rsplit("/", 1)[-1]
                    attrs = {k: str(v) for k, v in case["params"].items()}
                    attrs["dtype"] = case["dtype"].lower()
                    meta["names"][j] = _input_name(op, raw, attrs)
                    meta["attrs"][j] = attrs
                    meta["original"][j] = f"{raw} · {attrs['dtype']}"
                    meta["caseKeys"][j] = case["key"]
    for meta in keys.values():
        counts = collections.Counter(meta["names"].values())
        for j, name in meta["names"].items():
            if counts[name] > 1:
                attrs = meta["attrs"][j]
                details = " · ".join(f"{k}={attrs[k]}" for k in ("strides", "bias", "WINDOW", "res") if k in attrs)
                meta["names"][j] = name + " · " + (details or f"case {int(j) + 1}")
    return keys, indices


def _positive(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def cache_flush(summary):
    if "cache_flush" in summary:
        return summary["cache_flush"]
    return _legacy_cache_flush(REPO_ROOT, summary["sha"])


@functools.lru_cache(None)
def _legacy_cache_flush(repo, sha):
    # Legacy main summaries predate the field. This commit switched both drivers to a read flush.
    try:
        result = subprocess.run(["git", "merge-base", "--is-ancestor", "2d2b24e9400d22a3e0988e0d361233255fb9b550", sha],
                                cwd=repo, capture_output=True)
    except OSError:
        return "unknown"
    return {0: "read", 1: "write"}.get(result.returncode, "unknown")


def _branch_runs(summaries, indices, *, main):
    # The detector imports read_summaries from this module. Only rendering needs its timing and reliability rules.
    import tlx_ops_bench_regressions as detector

    def window_median(window, today):
        if len(window) == detector.BASELINE_SAMPLES and (today - window[0][0]).days <= detector.MAX_AGE_DAYS:
            return statistics.median(value for _, value in window)
        return None

    history = collections.defaultdict(lambda: collections.deque(maxlen=detector.BASELINE_SAMPLES))
    peaks = {}
    runs = []
    for summary in summaries:
        date = summary["date"]
        today = detector.day(date)
        flush = cache_flush(summary) if main else summary.get("cache_flush", "unknown")
        source = summary.get("backfill") if not main else None
        backfill = isinstance(source, dict)
        mode = detector.regime(summary), flush, backfill, bool(backfill and source.get("ungoverned"))
        ops, refs = {}, {}
        for op, result in summary["ops"].items():
            refs[op] = result.get("ref")
            for case in result["cases"]:
                label = f"{op} {case['direction']}"
                j = indices[label][case["dtype"], case["key"]]
                key = label, j, mode
                past = history[key]
                best = peaks.get(key)
                recent = window_median(past, today)
                status = STATUS_CODE.get(case["status"], "e")
                throughput = _positive(case.get("tlx_tflops")) if status != "e" else None
                speedup = _positive(case.get("speedup")) if throughput else None
                ref = _positive(case.get("ref_tflops"))
                noisy = not detector.reliable(case) if throughput else status == "n"
                ops.setdefault(label, {})[j] = [throughput, speedup, int(noisy), status, ref, best, recent]
                # A run can contribute to future baselines, never to its own. Keep peaks after the window expires.
                if throughput and not noisy:
                    past.append((today, throughput))
                    median = window_median(past, today)
                    if median is not None and (best is None or median > best):
                        peaks[key] = median
        run = {k: summary.get(k) for k in ("date", "sha", "timing", "torch", "runtime", "ci", "governed", "gpu")}
        run.update(id=date if main else f"{summary['run_id']}.{summary['run_attempt']}",
                   machine=summary.get("machine", "unknown"),
                   timestamp=today.isoformat() if main else summary["timestamp"], cache_flush=flush, env=numa(summary)
                   or "NUMA unknown", driver=summary.get("driver") or "not recorded", ops=ops, refs=refs)
        if not main:
            # A bare Actions link opens the latest attempt, which may have produced no valid measurements.
            url = f"https://github.com/{REPO}/actions/runs/{summary['run_id']}"
            if run["ci"]["run"] == url:
                run["ci"] = {**run["ci"], "run": f"{url}/attempts/{summary['run_attempt']}"}
        if backfill:
            # The push timestamp identifies the revision, not when the local GPU ran it.
            run["backfill"] = {k: source.get(k) for k in ("measurement", "measured_at", "ungoverned")}
        failed = {
            op: result.get("reason") or "No measurement"
            for op, result in summary["ops"].items()
            if result.get("failed") and not result["cases"]
        }
        if failed:
            run["failed"] = failed
        runs.append(run)
    return runs


def branch_data(runs, pushes):
    """Share case indices across branches but never mix their measurement histories."""
    by_gpu = collections.defaultdict(dict)
    for platform, nights in runs.items():
        for night in nights:
            _validate_run(night)
        by_gpu[platform]["main"] = sorted(nights, key=lambda n: n["date"])
    for branch, platforms in sorted(pushes.items()):
        for platform, summaries in platforms.items():
            # read_push_summaries orders valid runs by UTC timestamp, then numeric run ID.
            # Keep one whole revision per date before limiting history or indexing cases.
            daily = {summary["date"]: summary for summary in summaries}
            by_gpu[platform][branch] = list(daily.values())[-60:]
    branches = {"main": {}}
    for platform, series in sorted(by_gpu.items()):
        keys, indices = _case_catalog(series)
        for branch, summaries in series.items():
            branches.setdefault(branch, {})[platform.upper()] = {
                "keys": keys, "runs": _branch_runs(summaries, indices, main=branch == "main")
            }
    return branches


def page_data(runs):
    """The page's data, compacted: each case's description once per op, then per night only the numbers.

    mm alone is ~400 cases a night; repeating each case's inputs for every
    kept night would make the page megabytes of the same strings.
    """
    platforms = {}
    for platform, nights in runs.items():
        nights = sorted(nights, key=lambda n: n["date"])
        latest = nights[-1]
        catalog = {}  # op -> {case key: index}
        ops = {}
        for night in nights:
            for name, op in night["ops"].items():
                entry = ops.setdefault(name, {"cases": []})
                entry.update(ref=op.get("ref"), space=op.get("space"), cold=op.get("cold_compile"),
                             reason=op.get("reason"))
                index = catalog.setdefault(name, {})
                for c in op["cases"]:
                    if c["key"] not in index:
                        index[c["key"]] = len(entry["cases"])
                        entry["cases"].append([c["params"], c["direction"], c["dtype"], c["key"]])
        episode_cases = {op: [None] * len(index) for op, index in catalog.items()}
        for night in nights:
            for op, data in night["ops"].items():
                for c in data["cases"]:
                    episode_cases[op][catalog[op][c["key"]]] = [c["params"], c["direction"], c["dtype"], c["key"]]
        encoded = []
        for night in nights:
            runs_by_op = {}
            for name, op in night["ops"].items():
                row = [None] * len(ops[name]["cases"])
                for c in op["cases"]:
                    cell = [STATUS_CODE.get(c["status"], "e"), c["speedup"], c["tlx_tflops"], c["ref_tflops"]]
                    if night is latest:  # notes are only shown for the latest night
                        cell.append("; ".join(c["notes"]))
                    row[catalog[name][c["key"]]] = [round(v, 4) if isinstance(v, float) else v for v in cell]
                runs_by_op[name] = row
            encoded.append({"date": night["date"], "machine": night.get("machine", "unknown"), "ops": runs_by_op})
        meta = {k: latest.get(k) for k in PLATFORM_FIELDS}
        latest_ops = {name: ops[name] for name in latest["ops"]}
        platforms[platform] = {
            **meta, "ops": latest_ops, "historical_ops":
            {name: op
             for name, op in ops.items()
             if name not in latest_ops}, "nights": encoded, "events": events(nights), "episode_cases": episode_cases,
            "episodes": episodes(nights, catalog)
        }
    return {
        "repo": REPO, "tag": TAG, "threshold": EVENT_THRESHOLD, "platforms": platforms, "overview": overview_data(runs),
        "episode_policy": {"threshold": EVENT_THRESHOLD, "recovery": EPISODE_RECOVERY, "confirmation": 2}
    }


#: Cases listed under each op table's fold in the run summary; the rest are counted.
REPORT_ROWS = 20


def _cell(text, limit=160):
    """One line of free text, safe inside a Markdown table cell: a multi-line note keeps its first line and the
    source line a Triton CompilationError points its caret at."""
    lines = [l.strip() for l in (text or "").strip().splitlines() if l.strip()]
    if len(lines) > 2 and set(lines[-1]) == {"^"}:
        lines = [lines[0], lines[-2]]
    line = " ".join(lines[:2])
    line = line.replace("|", "\\|")
    return line if len(line) <= limit else line[:limit - 1] + "…"


def report(args):
    with open(args.summary) as fh:
        night = json.load(fh)
    lines = [f"### {night['platform'].upper()} · {night['version']} · `{night['sha'][:12]}`", ""]
    ci = night.get("ci")
    if ci:
        status = f"[{ci['tlx_test']}]({ci['run']})" if ci.get("run") else ci["tlx_test"]
        lines += [f"TLX tests on this commit: {status}", ""]
    bad = {}
    for op, o in sorted(night["ops"].items()):
        cases = [c for c in o["cases"] if c["status"] in ("pip", "error")]
        if cases:
            bad[op] = (len(o["cases"]), cases)
    if bad:
        lines += [
            "| Op | Cases | Below the perf floor | Worst speedup | In error |", "| --- | ---: | ---: | ---: | ---: |"
        ]
        for op, (total, cases) in bad.items():
            pip = [c for c in cases if c["status"] == "pip"]
            worst = min((c["speedup"] for c in pip if c.get("speedup")), default=None)
            lines.append(f"| {op} | {total} | {len(pip)} | {f'{worst:.3f}x' if worst else '-'} | "
                         f"{sum(c['status'] == 'error' for c in cases)} |")
        rows = sorted(((op, c) for op, (_, cases) in bad.items() for c in cases), key=lambda r:
                      (r[1]["status"] != "error", r[1].get("speedup") or 0))
        lines += [
            "", "<details><summary>Cases</summary>", "", "| Op | Case | Status | Speedup | Note |",
            "| --- | --- | --- | ---: | --- |"
        ]
        for op, c in rows[:REPORT_ROWS]:
            speedup = f"{c['speedup']:.3f}x" if c.get("speedup") else "-"
            lines.append(f"| {op} | `{c['key'].split('/', 2)[-1]}` | {c['status']} | {speedup} | "
                         f"{_cell((c.get('notes') or [''])[0])} |")
        if len(rows) > REPORT_ROWS:
            lines.append(f"| | {len(rows) - REPORT_ROWS} more in the summary JSON | | | |")
        lines += ["", "</details>", ""]
    alerts = []
    if args.regressions and os.path.exists(args.regressions):
        with open(args.regressions) as fh:
            alerts = json.load(fh)
    if alerts:
        lines += ["| Regression | Cases | Worst loss | Issue |", "| --- | ---: | ---: | --- |"]
        for a in alerts:
            numbers = [a["bisect_issue"]] if a.get("bisect_issue") else a.get("tracked_by", [])
            title = f"[perf-regression] {a['platform']} / {a['op']} / {a['direction']}"
            search = f"https://github.com/{REPO}/issues?{urlencode({'q': f'is:issue in:title \"{title}\"'})}"
            issue = ", ".join(f"#{n}" for n in numbers) if numbers else f"[search]({search})"
            worst = min(c["ratio"] for c in a["cases"])
            lines.append(f"| {a['op']} / {a['direction']} | {len(a['cases'])} | {1 - worst:.1%} | {issue} |")
        lines.append("")
    if not bad and not alerts:
        lines += ["No case below the perf floor or in error, and no regressions.", ""]
    print("\n".join(lines))


def render(args):
    runs, pushes, annotations = {}, {}, []
    with _summary_directory(args.source) as directory:
        if directory:
            runs = read_summaries(directory)
            if not args.source:
                download_push_summaries(directory)
            pushes = read_push_summaries(directory)
            if not args.source or os.path.exists(os.path.join(directory, ANNOTATIONS)):
                annotations = read_annotations(directory)
    # Keep page_data available to Python consumers without embedding a second copy of main's measurements.
    payload = {
        "repo": REPO, "tag": TAG, "branches": branch_data(runs, pushes), "overview": overview_data(runs), "annotations":
        [*annotations, *ci_annotations(runs)]
    }
    payload["investigation"] = investigation_data(payload["branches"])
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    with open(TEMPLATE) as fh:
        page = fh.read()
    if page.count("/*__DATA__*/null") != 1:
        raise SystemExit(f"{TEMPLATE} must contain the /*__DATA__*/null placeholder exactly once")
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "tlx_ops_bench_overview.svg"), "w") as fh:
        fh.write(overview_svg(payload["overview"]))
    out = os.path.join(args.outdir, "index.html")
    with open(out, "w") as fh:
        fh.write(page.replace("/*__DATA__*/null", data))
    count = sum(len(gpu["runs"]) for branch in payload["branches"].values() for gpu in branch.values())
    print(f"rendered {count} run(s), {len(data) // 1024} KB of data -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("dir")
    for flag in ("--platform", "--version", "--sha", "--out"):
        s.add_argument(flag, required=True)
    s.add_argument("--ci", default="", help="conclusion of the platform's TLX tests on --sha")
    s.add_argument("--ci-run", default="", help="the gpu-tests.yml run --ci comes from")
    s.add_argument("--run-id", default="", help="measuring workflow run id")
    s.add_argument("--run-attempt", default="", help="measuring workflow run attempt")
    a = sub.add_parser("archive")
    a.add_argument("summary")
    a.add_argument("--run-id", default="")
    a.add_argument("--run-attempt", default="")
    a.add_argument("--no-canonical", action="store_true")
    bf = sub.add_parser("backfill")
    bf.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("prune")
    p.add_argument("keep", type=int)
    rep = sub.add_parser("report")
    rep.add_argument("summary")
    rep.add_argument("--regressions", help="the regression detector's output for this night")
    r = sub.add_parser("render")
    r.add_argument("outdir")
    r.add_argument("--from", dest="source", help="read summaries from this directory instead of the release")
    args = parser.parse_args()
    {
        "summarize": summarize, "archive": archive, "backfill": backfill, "prune": prune, "report": report, "render":
        render
    }[args.cmd](args)


if __name__ == "__main__":
    main()
