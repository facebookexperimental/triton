#!/usr/bin/env python3
"""Publish and render the tlx.ops nightly perf dashboard.

  summarize DIR --platform P --version V --sha S --out FILE [--ci C --ci-run URL] [--run-id ID --run-attempt N]
      Condense one platform's python/test/tlx_benchmark artifacts into the
      public summary uploaded to the 'tlx-ops-bench' release. Raw artifacts
      carry the runner's hostname, GPU UUID and process list, so only
      benchmark fields are copied.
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
      the 'tlx-ops-bench' release inlined. Local previews read annotations.json
      from DIR when present. The page adds LLVM pin and upstream bundle events
      from measured wheel commits. It does not write the curated catalog.

      Curated rows require date (YYYYMMDD) and title. An omitted platform
      or op means all platforms or all ops. Optional direction and nonempty
      case_keys narrow an op. date_by_platform overrides the default date.
      kind labels the event; regression_id and role (onset or fix) pair rows.
      pr, issues, and label are optional. Use baseline_break for a known
      measurement boundary. op_notes retain narrowly scoped evidence when
      the parent event applies more widely.

      Date annotations by the first benchmark night that includes the
      change, not by the PR or issue date.
"""
import argparse
import ast
import collections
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
from urllib.parse import urlencode

REPO = os.environ.get("GITHUB_REPOSITORY", "facebookexperimental/triton")
TAG = "tlx-ops-bench"
ARCHIVE_TAG = "tlx-ops-bench-archive"
ASSET = re.compile(r"^(\d{8})\.([a-z0-9]+)\.json$")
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
    "bench_kda_decode.py", "norm_fwd": "bench_norm.py"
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
ARCH_TAGS = ("sm80", "sm90", "sm100", "sm107", "gfx942", "gfx950", "gfx1250")
#: Each op's kernel directory under third_party/tlx/ops/kernels/.
KERNEL_DIR = {
    "mm": "mm", "addmm": "addmm", "bmm": "bmm", "flash_attn": "flash_attn", "flash_attn_mxfp8": "flash_attn_mxfp8",
    "hstu_attn_dev": "hstu_attn", "hstu_cross_attn": "hstu_cross_attn", "kimi_delta_attention": "kda",
    "kda_paged_prefill": "kda", "kda_recurrent_decode": "kda", "grouped_gemm_mxfp8": "grouped_gemm_mxfp", "norm_fwd":
    "norm"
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
    summary = {
        "schema": 2,
        "platform": args.platform,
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
            if summary.get("schema") == 2:
                runs[summary["platform"]].append(summary)
    return runs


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
        dates = annotation.get("date_by_platform", {})
        if not isinstance(dates, dict) or not all(valid_date(date) for date in dates.values()):
            raise SystemExit(f"{error}: expected platform dates in YYYYMMDD format")
        if "case_keys" in annotation:
            keys = annotation["case_keys"]
            if not annotation.get("op") or not isinstance(keys, list) or not keys or not all(
                    isinstance(key, str) and key for key in keys):
                raise SystemExit(f"{error}: case_keys requires an op and nonempty keys")
        notes = annotation.get("op_notes", [])
        if not isinstance(notes, list) or not all(
                isinstance(note, dict) and all(
                    isinstance(note.get(key), str) and note[key].strip()
                    for key in ("platform", "op", "detail"))
                for note in notes):
            raise SystemExit(f"{error}: op_notes require platform, op, and detail")
        for source in (annotation, *notes):
            issues = source.get("issues", [])
            if not isinstance(issues, list) or not all(valid_issue(n) for n in issues):
                raise SystemExit(f"{error}: expected a list of positive issue numbers")
            if source.get("pr") is not None and not valid_issue(source["pr"]):
                raise SystemExit(f"{error}: expected a positive PR number")
    return annotations


def load_summaries(*, with_annotations=False):
    """Summaries and optional annotations from the release. Empty if there is no release yet."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            sh("gh", "release", "download", TAG, "--repo", REPO, "--pattern", "*.json", "--dir", tmp)
        except subprocess.CalledProcessError as exc:
            if "release not found" in exc.stderr:
                print(f"no {TAG} release to render", file=sys.stderr)
                return ({}, []) if with_annotations else {}
            # Any other failure, such as an HTTP 500 on one asset, fails the step so the last good page stays up.
            sys.exit(f"downloading the {TAG} release failed: {exc.stderr.strip()}")
        runs = read_summaries(tmp)
        return (runs, read_annotations(tmp)) if with_annotations else runs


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


def file_rank(path, op, platform):
    """How directly `path` bears on `op` on `platform` (1 = its kernel); None if it cannot affect it."""
    arch, backend = PLATFORM_TARGET.get(platform, ("", ""))
    name = path.rsplit("/", 1)[-1]
    kernel = re.match(r"third_party/tlx/ops/kernels/([^/]+)/", path)
    if kernel:
        if kernel.group(1) != KERNEL_DIR.get(op, op) or any(a in name and a != arch
                                                            for a in ARCH_TAGS) and arch not in name:
            return None
        return 2 if "shape" in name else 1
    if path == "third_party/tlx/ops/kernels/_shape_suites.py":
        return 2
    if path in DISPATCH:
        return 3
    if path.startswith("python/test/tlx_benchmark/"):
        script = BENCH_SCRIPT.get(op, f"bench_{op}.py")
        harness = path.startswith("python/test/tlx_benchmark/_harness/") or name in (script, "conftest.py")
        return 4 if harness else None
    if path.startswith(("third_party/nvidia/", "third_party/amd/")):
        return 5 if path.startswith(backend) else None
    if path.startswith(("lib/", "include/", "python/src/", "python/triton/compiler", "python/triton/language",
                        "python/triton/runtime")):
        return 6
    if path.startswith(("third_party/tlx/language", "third_party/tlx/dialect")):
        return 7
    return None


def suspects(found, op, platform, signature):
    """Commits that could explain `op` moving, by their most relevant file; ties keep git order (newest first).

    A host-side change (same µs lost at every size) ranks dispatch and harness
    above kernels. A _catalog.py edit that only registers other ops' or
    arches' kernels is not taken as dispatch.
    """
    ranked = []
    for c in found:
        files = c["files"]
        kernels = [f for f in files if f.startswith("third_party/tlx/ops/kernels/")]
        if kernels and not any(file_rank(f, op, platform) for f in kernels):
            files = [f for f in files if f != "third_party/tlx/ops/_catalog.py"]
        ranks = [r for r in (file_rank(f, op, platform) for f in files) if r]
        if ranks:
            best = min(ranks)
            key = best - 3.5 if signature == "host" and best in (3, 4) else best
            ranked.append((key, {"sha": c["sha"], "title": c["title"], "pr": c["pr"], "area": AREA[best]}))
    return [c for _, c in sorted(ranked, key=lambda kc: kc[0])]


def numa(night):
    return next((g for g in night.get("governed") or [] if g.startswith("NUMA")), None)


def env_changes(a, b):
    """What differs between two nights' environments, as {field, from, to}."""
    changes = [{"field": label, "from": a.get(f), "to": b.get(f)}
               for f, label in (("gpu", "GPU"), ("driver", "driver"), ("torch", "torch"), ("runtime", "runtime"),
                                ("triton", "Triton"))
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
    return changes


def environment_note(changes):
    differences = [f"{c['field']} from {c['from'] or 'not recorded'} to {c['to'] or 'not recorded'}" for c in changes]
    return "Environment changed: " + "; ".join(differences) + "."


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
                picked = re.search(r"^Picked \((\d+)\):$", body, re.MULTILINE)
                if "[Cherry-pick][BUNDLE]" in subject and picked:
                    pr = re.search(r"\(#(\d+)\)\s*$", subject)
                    record(("upstream", sha), platform, date, kind="upstream", title="Upstream Triton bundle",
                           label="BUNDLE", commit=sha, pr=int(pr.group(1)) if pr else None,
                           detail=f"The measured wheel includes a bundle of {picked.group(1)} upstream changes.")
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
            slower, faster = [], []
            for k in both:
                x, y = a[k], b[k]
                z = nxt.get(k) if nxt is not None else None
                if not (timed(x) and timed(y)) or nxt is not None and not timed(z):
                    continue
                dt = y["tlx_tflops"] / x["tlx_tflops"] - 1
                held = None if z is None else z["tlx_tflops"] / x["tlx_tflops"] - 1
                lx, ly = latency_us(x), latency_us(y)
                row = {
                    "key": k.split("/", 2)[-1], "base": round(x["tlx_tflops"], 2), "now": round(y["tlx_tflops"], 2),
                    "next": None if z is None else round(z["tlx_tflops"], 2), "dt": round(dt, 4), "us":
                    None if lx is None else round(lx, 1), "us_now": None if ly is None else round(ly, 1), "dus":
                    None if lx is None else round(ly - lx, 2)
                }
                if dt <= -EVENT_THRESHOLD and (held is None or held <= -EVENT_THRESHOLD):
                    slower.append(row)
                elif dt >= EVENT_THRESHOLD and (held is None or held >= EVENT_THRESHOLD):
                    faster.append(row)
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
        value = case.get("tlx_tflops") if case else None
        return value if case and case["status"] in ("ok", "pip") and isinstance(
            value, (int, float)) and math.isfinite(value) and value > 0 else None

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
            held = ratio <= 1 - EVENT_THRESHOLD if kind == "regression" else ratio >= 1 + EVENT_THRESHOLD
            if held:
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
        kind = "regression" if ratio <= 1 - EVENT_THRESHOLD else "lift" if ratio >= 1 + EVENT_THRESHOLD else None
        if kind:
            pending = (kind, i, baseline, healthy[-1][0], value)
        else:
            if len(healthy) < 3:
                healthy.append((i, value))
    if pending is not None:
        kind, start, baseline, base, value = pending
        records.append(begin(kind, start, baseline, base, value))
    return records


def episodes(nights, catalog):
    contexts = [
        json.dumps({k: n.get(k)
                    for k in ("gpu", "driver", "torch", "runtime", "governed", "timing")}, sort_keys=True)
        for n in nights
    ]
    streams = {}
    for i, night in enumerate(nights):
        for op, data in night["ops"].items():
            for case in data["cases"]:
                key = (op, case["key"])
                if key not in streams:
                    streams[key] = [None] * len(nights)
                streams[key][i] = case
    groups = {}
    for (op, key), series in streams.items():
        direction = next(c.get("direction", "") for c in series if c is not None)
        for row in case_episodes(series, contexts):
            kind, start = row.pop("kind"), row.pop("start")
            group = groups.setdefault((op, direction, kind, start),
                                      {"op": op, "direction": direction, "kind": kind, "start": start, "rows": []})
            group["rows"].append({"case": catalog[op][key], **row})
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
            encoded.append({"date": night["date"], "ops": runs_by_op})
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
    if args.improvements and os.path.exists(args.improvements):
        with open(args.improvements) as fh:
            jumps = json.load(fh)
        if jumps:
            lines += ["#### Overnight throughput gains", ""]
            # All rows in this report compare the same two platform nights.
            if jumps[0]["environment_changes"]:
                lines += [environment_note(jumps[0]["environment_changes"]), ""]
            lines += [
                "| Op | Gain | Common inputs | Dropped inputs | Commits | Top candidate |",
                "| --- | ---: | ---: | ---: | --- | --- |"
            ]
        for jump in jumps:
            a, b = jump["previous_sha"], jump["sha"]
            compare = f"[`{a[:9]}..{b[:9]}`](https://github.com/{REPO}/compare/{a}...{b})"
            candidate = "Needs attribution"
            if jump["candidates"]:
                top = jump["candidates"][0]
                link = (f"[#{top['pr']}](https://github.com/{REPO}/pull/{top['pr']})"
                        if top["pr"] else f"[`{top['sha']}`](https://github.com/{REPO}/commit/{top['sha']})")
                candidate = f"{link} {_cell(top['title'])}"
            lines.append(f"| {jump['op']} / {jump['direction']} | {jump['ratio'] - 1:+.2%} | {jump['compared']} | "
                         f"{len(jump['dropped_keys'])} | {compare} | {candidate} |")
    print("\n".join(lines))


def render(args):
    if args.source:
        runs = read_summaries(args.source)
        annotations = read_annotations(args.source) if os.path.exists(os.path.join(args.source, ANNOTATIONS)) else []
    else:
        runs, annotations = load_summaries(with_annotations=True)
    payload = page_data(runs)
    payload["annotations"] = [*annotations, *ci_annotations(runs)]
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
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
    print(f"rendered {sum(len(n) for n in runs.values())} run(s), {len(data) // 1024} KB of data -> {out}")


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
    rep.add_argument("--improvements", help="overnight throughput gains and candidate commits")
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
