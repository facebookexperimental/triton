import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

import tlx_ops_bench_dashboard as dash


def timed(key, tflops, M=1024, status="ok"):
    return {"key": f"mm/sm100/{key}", "status": status, "tlx_tflops": tflops, "params": {"M": M, "N": 1024, "K": 1024}}


def bench_night(date, sha, *cases, **env):
    return {
        "platform": "b200", "date": date, "sha": sha, "governed": env.pop("governed", []), "ops":
        {"mm": {"cases": list(cases)}}, **env
    }


def test_a_perf_event_needs_the_next_night_to_hold_it(monkeypatch):
    monkeypatch.setattr(dash, "commits", lambda a, b: [])
    nights = [
        bench_night("20260901", "a" * 40, timed("x", 100), timed("y", 100)),
        bench_night("20260902", "b" * 40, timed("x", 80), timed("y", 80)),
        bench_night("20260903", "c" * 40, timed("x", 80), timed("y", 100))
    ]
    ev = dash.events(nights)
    perf = ev[1]["perf"]["mm"]
    assert [r["key"] for r in perf["slower"]] == ["x"] and perf["n_faster"] == 0 and not perf["unconfirmed"]
    assert ev[2]["perf"]["mm"]["unconfirmed"] and [r["key"] for r in ev[2]["perf"]["mm"]["faster"]] == ["y"]


def test_suite_and_environment_changes_are_events(monkeypatch):
    monkeypatch.setattr(dash, "commits", lambda a, b: None)
    nights = [
        bench_night("20260901", "a" * 40, timed("x", 100), timed("y", 100), driver="570", governed=["NUMA 0"]),
        bench_night("20260902", "b" * 40, timed("x", 100), timed("y", 0, status="error"), timed("z", 100), driver="575",
                    governed=["NUMA 1"])
    ]
    ev = dash.events(nights)[1]
    suite = ev["suite"]["mm"]
    assert (suite["added"], suite["removed"], suite["broke"], suite["fixed"]) == (1, 0, 1, 0)
    assert {c["field"] for c in ev["env"]} == {"driver", "NUMA"}
    assert ev["commits"] is None and ev["perf"] == {}


def test_the_same_microseconds_lost_at_every_size_is_a_host_signature():
    host = [{"dus": 5.0, "dt": dt} for dt in (-0.5, -0.2, -0.1)]
    kernel = [{"dus": us, "dt": -0.2} for us in (1.0, 5.0, 20.0)]
    assert dash.signature(host)[0] == "host" and dash.signature(kernel)[0] == "kernel"


def test_file_rank_drops_other_ops_arches_and_backends():
    assert dash.file_rank("third_party/tlx/ops/kernels/mm/gemm_sm100.py", "mm", "b200") == 1
    assert dash.file_rank("third_party/tlx/ops/kernels/mm/gemm_gfx950.py", "mm", "b200") is None
    assert dash.file_rank("third_party/tlx/ops/kernels/flash_attn/gfx1250.py", "flash_attn", "h100") is None
    assert dash.file_rank("third_party/tlx/ops/kernels/mm/sm80.py", "mm", "b200") is None
    assert dash.file_rank("third_party/tlx/ops/kernels/flash_attn/fwd.py", "mm", "b200") is None
    assert dash.file_rank("third_party/amd/lib/foo.cpp", "mm", "b200") is None
    assert dash.file_rank("third_party/nvidia/lib/foo.cpp", "mm", "b200") == 5
    assert dash.file_rank("lib/Analysis/Alias.cpp", "mm", "b200") == 6
    assert dash.file_rank("third_party/tlx/ops/kernels/norm/sm90.py", "norm_fwd", "h100") == 1
    assert dash.file_rank("third_party/tlx/ops/kernels/fused/linear_rowscale/foo.py", "linear_rowscale", "h100") == 1


def test_candidates_follow_dispatch_even_in_nested_or_shared_directories():
    root = "third_party/tlx/ops/kernels/"
    assert dash.file_rank(root + "fused/rmsnorm_gate/gfx950.py", "rmsnorm_gate", "mi350") == 1
    assert dash.file_rank(root + "norm/sm100.py", "norm_fwd", "h100") == 1
    assert dash.file_rank(root + "moe/routing_gfx950.py", "moe", "mi350") is None
    assert dash.file_rank(root + "mm/gemm_sm1000.py", "mm", "b200") is None


def test_file_rank_keeps_shared_harness_and_paged_decode_benchmark():
    root = "python/test/tlx_benchmark/"
    assert dash.file_rank(root + "test_ops_perf.py", "mm", "b200") == 4
    assert dash.file_rank(root + "bench_paged_decode.py", "paged_attention_decode", "b200") == 4
    assert dash.file_rank(root + "bench_paged_decode.py", "mm", "b200") is None


def test_file_rank_covers_the_shared_kernel_files():
    assert dash.file_rank("third_party/tlx/ops/kernels/mm/sm90.py", "addmm", "h100") == 1
    assert dash.file_rank("third_party/tlx/ops/kernels/mm/_sm100_core.py", "addmm", "b200") == 1
    assert dash.file_rank("third_party/tlx/ops/kernels/mm/gfx950.py", "moe", "mi350") == 1
    assert dash.file_rank("third_party/tlx/ops/kernels/mm/gfx950.py", "moe_routing", "mi350") is None
    assert dash.file_rank("third_party/tlx/ops/kernels/moe/gfx950.py", "moe_routing", "mi350") is None
    assert dash.file_rank("third_party/tlx/ops/kernels/moe/routing_gfx950.py", "moe_routing", "mi350") == 1
    assert dash.file_rank("third_party/tlx/ops/kernels/moe/_routing_shapes.py", "moe", "mi350") is None
    assert dash.file_rank("third_party/tlx/ops/kernels/_shape_suites.py", "mm", "mi350") == 2
    assert dash.file_rank("third_party/tlx/ops/kernels/__init__.py", "mm", "b200") == 3


def test_suspects_rank_by_area_and_a_host_signature_promotes_dispatch():
    found = [{"sha": "c1", "title": "compiler", "pr": 1, "files": ["lib/Analysis/Alias.cpp"]},
             {"sha": "c2", "title": "dispatch", "pr": 2, "files": ["third_party/tlx/ops/__init__.py"]},
             {"sha": "c3", "title": "kernel", "pr": 3, "files": ["third_party/tlx/ops/kernels/mm/gemm_sm100.py"]}, {
                 "sha": "c4", "title": "other op", "pr": 4, "files":
                 ["third_party/tlx/ops/kernels/flash_attn/fwd.py", "third_party/tlx/ops/_catalog.py"]
             }, {"sha": "c5", "title": "docs", "pr": 5, "files": ["README.md"]}]
    assert [c["sha"] for c in dash.suspects(found, "mm", "b200", "kernel")] == ["c3", "c2", "c1"]
    assert [c["sha"] for c in dash.suspects(found, "mm", "b200", "host")] == ["c2", "c3", "c1"]


def test_a_change_the_next_night_cannot_check_stays_unconfirmed(monkeypatch):
    monkeypatch.setattr(dash, "commits", lambda a, b: [])
    nights = [
        bench_night("20260901", "a" * 40, timed("x", 100)),
        bench_night("20260902", "b" * 40, timed("x", 80)), {**bench_night("20260903", "c" * 40), "ops": {}}
    ]
    perf = dash.events(nights)[1]["perf"]["mm"]
    assert perf["unconfirmed"] and perf["n_slower"] == 1 and perf["slower"][0]["next"] is None


def test_skipped_operator_remains_visible_alongside_measurements(tmp_path):
    raw = {
        "env": {"ref": "torch.matmul", "space": "heuristic"},
        "results": [{
            "case":
            {"op": "mm", "key": "mm/gfx950/float16/256", "input": "((), {})", "direction": "fwd", "dtype": "float16"},
            "status": "ok",
            "speedup": 1.0,
            "tlx": {"mean": 10.0},
            "ref": {"mean": 10.0},
        }],
    }
    (tmp_path / "mm.json").write_text(json.dumps(raw))
    suite = ET.Element("testsuite")
    test = ET.SubElement(suite, "testcase", name="test_op_perf[bench_addmm]")
    ET.SubElement(test, "skipped", message="no implementation")
    ET.ElementTree(suite).write(tmp_path / "bench.xml")
    out = tmp_path / "summary.json"
    dash.summarize(
        SimpleNamespace(dir=str(tmp_path), platform="mi350", version="3.9.0.dev20261029", sha="a" * 40, out=str(out),
                        ci="", ci_run=""))
    summary = json.loads(out.read_text())
    ops = summary["ops"]
    assert ops["addmm"]["reason"] == "no implementation"
    assert ops["addmm"]["cases"] == []
    assert len(ops["mm"]["cases"]) == 1
    assert ops["mm"]["cases"][0]["tlx_tflops"] == 10.0
    page = dash.page_data({"mi350": [summary]})["platforms"]["mi350"]
    assert page["ops"]["addmm"]["reason"] == "no implementation"
    assert page["ops"]["addmm"]["cases"] == []
    assert page["nights"][0]["ops"]["addmm"] == []


def test_machine_groups_runs_by_host_without_publishing_raw_identifiers(tmp_path):

    def summarize(host, uuid):
        env = {"host": host, "gpu": {"uuid": uuid}, "governed": {"applied": ["NUMA node 0 (192 CPUs)"]}}
        case = {"op": "mm", "key": "mm/gfx950/x", "input": "((), {})", "direction": "fwd", "dtype": "float16"}
        (tmp_path / "raw.json").write_text(json.dumps({"env": env, "results": [{"case": case, "status": "ok"}]}))
        out = tmp_path / "summary.json"
        dash.summarize(
            SimpleNamespace(dir=str(tmp_path), platform="mi350", version="3.9.0.dev20261212", sha="a" * 40,
                            out=str(out), ci="", ci_run=""))
        text = out.read_text()
        assert host not in text and (not uuid or uuid not in text)
        summary = json.loads(text)
        assert summary["governed"] == env["governed"]["applied"]
        return summary["machine"]

    first = summarize("runner-east", None)
    assert first != "unknown" and first == summarize("runner-east", "GPU-private")
    assert first != summarize("runner-west", None)


def test_page_data_retains_original_case_keys_with_shared_input_params():
    keys = [f"moe_routing/gfx950/float32/{shape}" for shape in ["64x256x8", "512x256x8", "16x256x8"]]
    cases = [{
        "key": key, "params": {"topk": "8"}, "direction": "fwd", "dtype": "fp32", "status": "ok", "speedup": 1,
        "tlx_tflops": 1, "ref_tflops": 1, "notes": []
    } for key in keys]
    night = {"platform": "mi350", "date": "20261212", "sha": "a" * 40, "ops": {"moe_routing": {"cases": cases}}}
    catalog = dash.page_data({"mi350": [night]})["platforms"]["mi350"]["ops"]["moe_routing"]["cases"]
    assert catalog == [[{"topk": "8"}, "fwd", "fp32", key] for key in keys]


def test_summary_preserves_autotune_choices_and_accepts_older_artifacts(tmp_path):
    decisions = [{
        "kernel": "kernels.attention",
        "phase": "warmup",
        "key": ["64", "64", "480", "1024", "4"],
        "config": {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 4, "num_stages": 2, "num_ctas": 1},
        "selection": "cached",
        "selected_by_case": "serving/Z37",
        "candidates": [],
    }]
    old = {
        "case": {
            "op": "hstu_cross_attn", "key": "serving/Z37", "input": "((), {'Z': 37})", "direction": "fwd", "dtype":
            "bfloat16"
        },
        "status": "ok",
        "tlx": {"mean": 226.0, "p50": 227.0},
    }
    new = {
        **old, "case": {**old["case"], "key": "serving/Z40", "input": "((), {'Z': 40})"}, "best_config":
        "BM=128 BN=64 w4 s2", "autotune": decisions
    }
    (tmp_path / "raw.json").write_text(json.dumps({"env": {}, "results": [old, new]}))
    out = tmp_path / "summary.json"
    dash.summarize(
        SimpleNamespace(dir=str(tmp_path), platform="mi350", version="3.9.0.dev20261118", sha="a" * 40, out=str(out),
                        ci="", ci_run=""))
    cases = json.loads(out.read_text())["ops"]["hstu_cross_attn"]["cases"]
    assert cases[0]["best_config"] is None and cases[0]["autotune"] == []
    assert cases[1]["best_config"] == new["best_config"] and cases[1]["autotune"] == decisions
    assert cases[1]["tlx_tflops"] == 226.0 and cases[1]["tlx_p50"] == 227.0


def test_overview_uses_valid_comparisons_and_separates_directions():

    def case(key, ratio, direction="fwd", status="ok"):
        return {**timed(key, 100, status=status), "speedup": ratio, "ref_tflops": 100 / ratio, "direction": direction}

    night = bench_night("20261109", "a" * 40, case("a", 4), case("b", 1, status="noisy"),
                        case("error", 100, status="error"), case("bwd", 3, direction="bwd"))
    night["ops"]["mm"]["ref"] = "torch.matmul"
    night["ops"]["no_reference"] = {"cases": [case("no-ref", 9)], "ref": ""}
    overview = dash.overview_data({"b200": [night]})[0]
    rows = {(r["op"], r["direction"]): r for r in overview["rows"]}
    fwd = rows["mm", "fwd"]
    assert math.isclose(fwd["speedup"], 2)
    assert (fwd["compared"], fwd["cases"], fwd["errors"], fwd["noisy"]) == (2, 3, 1, 1)
    assert math.isclose(rows["mm", "bwd"]["speedup"], 3)
    assert rows["no_reference", "fwd"]["speedup"] is None
    assert rows["no_reference", "fwd"]["compared"] == 0
    assert overview["source"].endswith("20261109.b200.json")
    svg = ET.fromstring(dash.overview_svg([overview]))
    assert "2.00×" in list(svg.itertext())


def test_overview_does_not_fill_a_skipped_latest_night_from_history():
    older = bench_night("20261108", "a" * 40, {**timed("old", 100), "direction": "fwd", "speedup": 2, "ref_tflops": 50})
    older["ops"]["mm"]["ref"] = "torch.matmul"
    latest = bench_night("20261109", "b" * 40)
    latest["ops"]["mm"].update(ref=None, reason="no implementation")
    overview = dash.overview_data({"mi350": [latest, older]})[0]
    assert overview["date"] == "20261109"
    row = overview["rows"][0]
    assert row["speedup"] is None and row["compared"] == row["cases"] == 0
    assert row["reason"] == "no implementation"


def test_render_publishes_the_measured_overview_diagram(tmp_path):
    source = tmp_path / "summaries"
    source.mkdir()
    night = bench_night("20261109", "a" * 40)
    night["schema"] = 2
    (source / "20261109.b200.json").write_text(json.dumps(night))
    output = tmp_path / "site"
    dash.render(SimpleNamespace(source=str(source), outdir=str(output)))
    assert 'src="tlx_ops_bench_overview.svg"' in (output / "index.html").read_text()
    svg = ET.parse(output / "tlx_ops_bench_overview.svg")
    assert "B200 · 2026-11-09" in list(svg.getroot().itertext())


@pytest.mark.parametrize("source_kind", ["local", "release"])
def test_render_includes_edited_annotations_without_changing_measurements(tmp_path, monkeypatch, source_kind):
    source = tmp_path / "summaries"
    source.mkdir()
    catalog = source / "annotations.json"
    night = bench_night("20261109", "a" * 40)
    night["schema"] = 2
    (source / "20261109.b200.json").write_text(json.dumps(night))
    output = tmp_path / "site"
    args = SimpleNamespace(source=str(source) if source_kind == "local" else None, outdir=str(output))

    def download(*command):
        if command[1] == "api":
            return ""
        target = command[command.index("--dir") + 1]
        for path in source.iterdir():
            shutil.copy(path, target)
        return ""

    monkeypatch.setattr(dash, "sh", download)

    def render_with(annotations):
        catalog.write_text(json.dumps(annotations))
        dash.render(args)
        page = (output / "index.html").read_text()
        return json.JSONDecoder().raw_decode(page.split("const RAW = ", 1)[1])[0]

    before = render_with([])
    rows = [{
        "date": "20261109", "platform": "b200", "op": "mm", "direction": "fwd", "title": "Fixed", "detail":
        "Notes for the event", "pr": 123, "issues": [456]
    }]
    after = render_with(rows)
    assert after.pop("annotations") == rows
    assert before.pop("annotations") == []
    assert before == after


@pytest.mark.parametrize("input_value,group,has_reference", [
    ("mxfp8:layer:4096x256:default:q1:j0", "none", False),
    ("mxfp8:layer:4096x256:default:q1:j0", "dir", False),
    ("plain:layer:128x384:default:q1:j0", "none", True),
    ("", "none", True),
])
def test_chart_units_follow_the_selected_measurements(tmp_path, input_value, group, has_reference):
    chrome = os.environ.get("CHROME_BIN") or shutil.which("chromium") or shutil.which("google-chrome")
    if not chrome:
        pytest.skip("Chromium is needed to check rendered chart units")
    cases = [{
        "key": f"norm_fwd/sm100/{family}",
        "params": {"input": value},
        "direction": "fwd",
        "dtype": "bf16",
        "status": "ok",
        "speedup": ratio,
        "tlx_tflops": throughput,
        "ref_tflops": reference,
        "notes": [],
    } for family, value, ratio, throughput, reference in [
        ("mxfp8", "mxfp8:layer:4096x256:default:q1:j0", None, 0.8196, None),
        ("plain", "plain:layer:128x384:default:q1:j0", 1.5, 3.0, 2.0),
    ]]
    night = bench_night("20261111", "a" * 40)
    night.update(schema=2, ops={"norm_fwd": {"ref": "torch (plain/softmax); CUDA graphs", "cases": cases}})
    source = tmp_path / "summaries"
    source.mkdir()
    (source / "20261111.b200.json").write_text(json.dumps(night))
    site = tmp_path / "site"
    dash.render(SimpleNamespace(source=str(source), outdir=str(site)))
    url = (site / "index.html").as_uri() + f"#tab=trending&platform=b200&op=norm_fwd&dir=fwd&group={group}"
    if input_value:
        url += f"&in.input={input_value}"
    result = subprocess.run([
        chrome,
        "--headless",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-background-networking",
        f"--user-data-dir={tmp_path / 'chrome'}",
        "--virtual-time-budget=1500",
        "--dump-dom",
        url,
    ], capture_output=True, text=True, check=True, timeout=30)
    assert '<canvas id="plot2"' in result.stdout
    scope = re.search(r'id="scope">([^<]+)', result.stdout)
    assert scope and scope[1].endswith("×" if has_reference else "TFLOP/s")
    assert ('<strong>1.50×</strong>' if has_reference else '<strong>0.820</strong>') in result.stdout
    assert not re.search(r'(?:cx|cy|points|x|y)="[^"]*(?:NaN|Infinity)', result.stdout)


@pytest.mark.parametrize("values,kind,start,recovered", [
    ([100, 100, 120, 120, 121], "lift", 2, None),
    ([100, 100, 80, 80, 88, 92], "regression", 2, None),
    ([100, 100, 80, 80, 92, 96, 97], "regression", 2, 5),
])
def test_episodes_compare_with_the_pre_change_level(values, kind, start, recovered):
    series = [timed("x", v) for v in values]
    rows = dash.case_episodes(series, ["same"] * len(series))
    assert len(rows) == 1
    row = rows[0]
    assert (row["kind"], row["start"], row["recovered"]) == (kind, start, recovered)
    assert row["baseline"] == 100 and row["confirmed"] == 3
    assert row["last"] == len(values) - 1


def test_recovery_is_not_a_lift_unless_it_exceeds_the_healthy_level():
    series = [timed("x", v) for v in [100, 80, 80, 100, 100]]
    rows = dash.case_episodes(series, ["same"] * len(series))
    assert len(rows) == 1 and rows[0]["recovered"] == 3
    series[-2:] = [timed("x", 120), timed("x", 120)]
    rows = dash.case_episodes(series, ["same"] * len(series))
    assert [r["kind"] for r in rows] == ["regression", "lift"]
    assert rows[1]["baseline"] == 100 and rows[1]["start"] == 3


@pytest.mark.parametrize("bad", [None, timed("x", 100, status="noisy"), timed("x", 100, status="error")])
def test_missing_or_untrusted_measurements_cannot_confirm_recovery(bad):
    series = [timed("x", 100), timed("x", 80), timed("x", 80), timed("x", 100), bad, timed("x", 100)]
    row = dash.case_episodes(series, ["same"] * len(series))[0]
    assert row["recovered"] is None and row["baseline"] == 100
    series.append(timed("x", 100))
    assert dash.case_episodes(series, ["same"] * len(series))[0]["recovered"] == 5


@pytest.mark.parametrize("values,kind", [
    ([100, 100, 100, 96, 92, 88, 84], "regression"),
    ([100, 100, 100, 104, 108, 112, 116], "lift"),
])
def test_gradual_movements_do_not_redefine_the_normal_baseline(values, kind):
    series = [timed("x", v) for v in values]
    rows = dash.case_episodes(series, ["same"] * len(series))
    assert len(rows) == 1 and rows[0]["kind"] == kind
    assert rows[0]["baseline"] == 100 and rows[0]["start"] == 5 and rows[0]["confirmed"] == 6


@pytest.mark.parametrize("values,lift_start", [
    ([100, 80, 80, 100, 120, 120], 4),
    ([100, 80, 80, 100, 100, 120, 120], 5),
])
def test_a_lift_on_the_recovery_boundary_keeps_the_healthy_baseline(values, lift_start):
    series = [timed("x", v) for v in values]
    rows = dash.case_episodes(series, ["same"] * len(series))
    assert [r["kind"] for r in rows] == ["regression", "lift"]
    assert rows[0]["recovered"] == 3
    assert rows[1]["baseline"] == 100 and rows[1]["start"] == lift_start
    assert rows[1]["confirmed"] == lift_start + 1


def test_reference_only_changes_are_not_tlx_movements():
    series = [{**timed("x", 100), "speedup": ratio, "ref_tflops": 100 / ratio} for ratio in [1, 1, 2, 2]]
    assert dash.case_episodes(series, ["same"] * len(series)) == []


def test_a_later_lift_does_not_rewrite_the_earlier_lift():
    series = [timed("x", v) for v in [100, 120, 120, 120, 150, 150]]
    rows = dash.case_episodes(series, ["same"] * len(series))
    assert len(rows) == 2
    assert rows[0]["end"] == 3 and rows[0]["peak"] == 1.2
    assert rows[1]["start"] == 4 and rows[1]["baseline"] == 120


def test_a_transient_drop_does_not_become_a_completed_episode():
    series = [timed("x", v) for v in [100, 80, 100, 100]]
    assert dash.case_episodes(series, ["same"] * len(series)) == []
    series = [timed("x", 100), timed("x", 80)]
    row = dash.case_episodes(series, ["same"] * len(series))[0]
    assert row["confirmed"] is None and row["recovered"] is None


def test_an_environment_change_does_not_recover_an_old_regression():
    series = [timed("x", v) for v in [100, 80, 80, 100, 100]]
    rows = dash.case_episodes(series, ["old", "old", "old", "new", "new"])
    assert len(rows) == 1 and rows[0]["recovered"] is None
    assert rows[0]["context_changed"] and rows[0]["last"] == 2


def test_episode_membership_is_not_truncated_or_hidden_by_partial_recovery():
    nights = []
    for i in range(5):
        cases = [timed(str(k), 100 if i == 0 or i >= 3 and k < 74 else 80) for k in range(75)]
        nights.append(bench_night(f"2026110{i + 1}", "a" * 40, *cases))
    catalog = {"mm": {c["key"]: i for i, c in enumerate(nights[0]["ops"]["mm"]["cases"])}}
    groups = dash.episodes(nights, catalog)
    assert len(groups) == 1
    rows = groups[0]["rows"]
    assert len(rows) == 75 and len({r["case"] for r in rows}) == 75
    assert sum(r["recovered"] is not None for r in rows) == 74
    assert rows[-1]["recovered"] is None and rows[-1]["baseline"] == 100


def test_annotation_catalog_rejects_a_note_without_scope(tmp_path):
    annotation = {"date": "20261209", "title": "L2 flush", "op_notes": [{"op": "mm", "detail": "A scoped measurement"}]}
    (tmp_path / "annotations.json").write_text(json.dumps([annotation]))
    with pytest.raises(SystemExit, match="op_notes require platform, op, and detail"):
        dash.read_annotations(tmp_path)


def event_case(key, throughput=100):
    return {
        **timed(key, throughput), "direction": "fwd", "dtype": "bf16", "speedup": throughput / 100, "ref_tflops": 100,
        "notes": []
    }


def write_event_night(directory, platform, date, sha, *cases):
    night = bench_night(date, sha, *cases)
    night.update(platform=platform, schema=2)
    night["ops"]["mm"]["ref"] = "torch.matmul"
    (directory / f"{date}.{platform}.json").write_text(json.dumps(night))


def test_ci_events_follow_measured_wheels_not_empty_or_repeated_nights(tmp_path, monkeypatch):
    repo = tmp_path / "git"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    manifest = repo / "cmake" / "meta-llvm-info.json"
    manifest.parent.mkdir()

    def commit(pin, message):
        manifest.write_text(json.dumps({"llvm_hash": pin * 40, "build_number": 1}))
        git("add", "cmake")
        git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "--quiet", "-m", message)
        return git("rev-parse", "HEAD")

    before = commit("a", "Initial pin")
    amd_manifest = manifest.with_name("meta-amd-llvm-info.json")
    amd_manifest.write_text(json.dumps({"llvm_hash": "c" * 40, "build_number": 1}))
    after = commit("b",
                   "[triton][beta] [Cherry-pick][BUNDLE] Cherry-pick 4 upstream(#1 #2 #3 #4) (#123)\n\nPicked (4):")
    monkeypatch.setattr(dash, "REPO_ROOT", repo)
    source = tmp_path / "summaries"
    source.mkdir()
    for platform in ("h100", "mi350"):
        write_event_night(source, platform, "20261208", before, event_case("x"))
        write_event_night(source, platform, "20261209", after, *([event_case("x")] if platform == "h100" else []))
        write_event_night(source, platform, "20261210", after, event_case("x"))
    write_event_night(source, "b200", "20261208", "f" * 40, event_case("x"))
    write_event_night(source, "b200", "20261209", after, event_case("x"))
    output = tmp_path / "site"
    dash.render(SimpleNamespace(source=str(source), outdir=str(output)))
    payload = json.JSONDecoder().raw_decode((output / "index.html").read_text().split("const RAW = ", 1)[1])[0]
    graph = payload["investigation"]
    assert graph["tips"][after] == after
    assert graph["commits"][after]["parents"] == [before]
    assert graph["commits"][after]["pr"] == 123
    assert graph["commits"][after]["bundle"] == 4
    assert graph["commits"][after]["pinChanges"] == ["amd-llvm", "llvm"]
    assert "f" * 40 not in graph["tips"]
    rows = payload["annotations"]
    assert {row["kind"] for row in rows} == {"llvm", "upstream"}
    assert len(rows) == 2
    for row in rows:
        assert row["source"] == "ci" and row["date"] == "20261209"
        assert row["date_by_platform"] == {"h100": "20261209", "mi350": "20261210"}
        assert row["commit"] == after and row["pr"] == 123


def test_legacy_night_has_unknown_machine(tmp_path):
    write_event_night(tmp_path, "mi350", "20261209", "a" * 40, event_case("one"))
    nights = dash.read_summaries(tmp_path)
    assert nights["mi350"][0]["machine"] == "unknown"
    assert dash.branch_data(nights, {})["main"]["MI350"]["runs"][0]["machine"] == "unknown"
    (tmp_path / "20261209.mi350.json").rename(tmp_path / "20261209.mi350.legacy.0123456789ab.json")
    assert dash.read_archive(tmp_path)["mi350"][0]["machine"] == "unknown"


def test_machine_lines_keep_interleaved_runs_separate(tmp_path):
    source = tmp_path / "summaries"
    source.mkdir()
    for day, machine, value in [(9, None, 90), (10, "aaa", 100), (11, "bbb", 80), (12, "aaa", 101)]:
        date = f"202612{day:02}"
        night = bench_night(date, "a" * 40, event_case("one", value), schema=2)
        if machine:
            night["machine"] = machine
        (source / f"{date}.b200.json").write_text(json.dumps(night))
    site = tmp_path / "site"
    dash.render(SimpleNamespace(source=str(source), outdir=str(site)))
    check_chart(
        tmp_path, site, "#tab=trending&platform=b200&op=mm&dir=fwd&metric=t&group=machine", r'''
      for (const [i, machine, value] of [[0, 'unknown', 90], [1, 'aaa', 100], [2, 'bbb', 80], [3, 'aaa', 101]]) {
        const select = document.querySelector('[aria-label="Inspect run"]');
        select.selectedIndex = i;
        select.dispatchEvent(new Event('change'));
        const rows = [...document.querySelectorAll('#plotKeys .krow')];
        const measured = rows.filter(row => Number(row.querySelector('strong').textContent) > 0);
        if (rows.length !== 3 || measured.length !== 1 || !measured[0].textContent.includes(machine) ||
            Number(measured[0].querySelector('strong').textContent) !== value ||
            !document.querySelector('#listcontext').textContent.includes(machine)) throw Error('wrong line on run ' + i);
      }
    ''')


@pytest.mark.parametrize("group", ["machine", "dtype"])
def test_same_branch_comparison_always_uses_the_earlier_run_as_baseline(tmp_path, group):
    source = tmp_path / "summaries"
    source.mkdir()
    for date, machine, value in [("20261210", "bbb", 402), ("20261211", "aaa", 110)]:
        night = bench_night(date, machine[0] * 40, event_case("one", value), schema=2, machine=machine)
        (source / f"{date}.b200.json").write_text(json.dumps(night))
    site = tmp_path / "site"
    dash.render(SimpleNamespace(source=str(source), outdir=str(site)))
    check_chart(
        tmp_path, site, f"#tab=trending&platform=b200&op=mm&dir=fwd&metric=t&group={group}", r'''
      function click(date, shiftKey) {
        const canvas = document.querySelector('#plot2');
        const rect = canvas.getBoundingClientRect();
        const point = chartTargets.find(t => t.p.r.date === date);
        canvas.dispatchEvent(new MouseEvent('click', {
          shiftKey, clientX: rect.left + point.x * rect.width * devicePixelRatio / canvas.width,
          clientY: rect.top + point.y * rect.height * devicePixelRatio / canvas.height,
        }));
      }
      for (const [first, second] of [['20261210', '20261211'], ['20261211', '20261210']]) {
        click(first, false);
        click(second, true);
        const bar = document.querySelector('.investigationBar');
        const range = bar.querySelector('a')?.getAttribute('href');
        if (!range?.endsWith('/compare/' + 'b'.repeat(40) + '...' + 'a'.repeat(40)))
          throw Error(first + ' first: ' + bar.textContent);
      }
    ''')


@pytest.mark.parametrize("scenario", ["scopes", "pair", "historical"])
def test_annotations_drive_the_existing_chart_scope_and_keep_event_evidence(tmp_path, scenario):
    source = tmp_path / "summaries"
    source.mkdir()
    for platform in ("h100", "mi350"):
        for date in ("20261209", "20261210", "20261212"):
            write_event_night(source, platform, date, "a" * 40, event_case("one"), event_case("two"),
                              event_case("unrelated"))
    if scenario == "historical":
        night = bench_night("20261213", "a" * 40)
        night.update(platform="mi350", schema=2, ops={})
        (source / "20261213.mi350.json").write_text(json.dumps(night))
    pair = {"kind": "regression", "regression_id": "test-mm", "op": "mm", "direction": "fwd", "platform": "mi350"}
    rows = [
        {
            "date": "20261209", "date_by_platform": {"mi350": "20261210"}, "kind": "measurement", "pr": 5593,
            "baseline_break": True, "title": "L2 read flush"
        },
        {
            "date": "20261210", "platform": "mi350", "op": "mm", "direction": "fwd", "title": "Legacy op PR", "pr": 12,
            "issues": []
        },
        {"date": "20261210", "platform": "mi350", "label": "ENV", "title": "Runner environment"},
        {
            **pair, "role": "onset", "date": "20261210", "title": "Measured onset", "issues": [50], "case_keys":
            ["mm/sm100/one", "mm/sm100/two"]
        },
        {
            **pair, "role": "fix", "date": "20261212", "title": "Only one input recovered", "pr": 31, "case_keys":
            ["mm/sm100/two"]
        },
    ]
    (source / "annotations.json").write_text(json.dumps(rows))
    site = tmp_path / "site"
    dash.render(SimpleNamespace(source=str(source), outdir=str(site)))
    script = r'''
      const q = (s) => document.querySelector(s);
      const all = (s) => [...document.querySelectorAll(s)];
      const check = (ok, reason) => { if (!ok) throw Error(reason); };
      const cases = () => new URLSearchParams(location.hash.slice(1)).getAll('case');
      const marker = title => all('.groupButton').find(n => n.getAttribute('aria-label').includes(title));
      function openEvent(title) {
        marker(title).click();
        const menu = q('#prMenu');
        if (menu) all('#prMenu button').find(n => n.textContent.includes(title)).click();
      }
    '''
    url = "#tab=trending&platform=mi350&op=mm&dir=fwd&ev=20261210"
    if scenario == "scopes":
        script += r'''
          check(marker('L2 read flush') && marker('Legacy op PR'), 'overlapping annotations lost');
          openEvent('L2 read flush');
          check(q('#eventPanel').textContent.includes('not directly comparable'), 'missing measurement boundary');
          const before = location.hash, canvas = q('#plot2'), rows = all('#listwrap tbody tr').length;
          openEvent('Measured onset');
          check(!q('a[href*="/pull/undefined"]') && !!q('a[href$="/issues/50"]'), 'bad source link');
          check(q('#eventPanel').offsetHeight && !q('#eventPanel .related').open, 'expand only the current event');
          check(q('#plot2') === canvas && location.hash === before && all('#listwrap tbody tr').length === rows,
                'reading an annotation changed the chart or filtered the table');
          q('#applyEventFilter').click();
          check(cases().join(',') === 'mm/sm100/one,mm/sm100/two', 'expected exactly two input keys');
          check(all('#plotKeys .krow').length === 2, 'expected one line per selected input');
          q('#eventPanel .eventHeading button').click();
          check(location.hash === before && cases().length === 0, 'original view not restored');
        '''
    else:
        script += r'''
          openEvent('Measured onset');
          check(q('#eventPanel').textContent.includes('partial'), 'partial fix must not imply full recovery');
          const before = location.hash;
          q('#eventPanel .related summary').click();
          q('#eventPanel .related button').click();
          check(location.hash === before && cases().length === 0, 'reading related events changed the selection');
          check(q('#eventPanel a[href$="/pull/31"]'), 'missing fix PR');
          q('#applyEventFilter').click();
          check(cases().join(',') === 'mm/sm100/two', 'fix must filter its own input, including historical cases');
          check(q('[aria-label="Inspect run"]').value.endsWith('20261212'), 'fix date lost');
        '''
    check_chart(tmp_path, site, url, script)


def check_chart(tmp_path, site, url, script):
    chrome = os.environ.get("CHROME_BIN") or shutil.which("chromium") or shutil.which("google-chrome")
    if not chrome:
        pytest.skip("Chromium is needed to check the rendered chart")
    page = site / "index.html"
    page.write_text(page.read_text().replace(
        "</body>", "<script>try {\n" + script +
        "document.body.dataset.test = 'passed';\n} catch (e) {document.body.dataset.test = e.message;}\n</script></body>"
    ))
    result = subprocess.run([
        chrome,
        "--headless",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-background-networking",
        f"--user-data-dir={tmp_path / 'chrome'}",
        "--dump-dom",
        page.as_uri() + url,
    ], capture_output=True, text=True, check=True, timeout=30)
    match = re.search(r'<body[^>]*data-test="([^"]+)"', result.stdout)
    assert match and match.group(1) == "passed", match.group(1) if match else result.stderr


def test_historical_episode_inputs_remain_addressable_after_an_op_disappears(monkeypatch):
    monkeypatch.setattr(dash, "commits", lambda a, b: [])
    case = {**timed("x", 100), "direction": "fwd", "dtype": "bf16", "speedup": 1, "ref_tflops": 100, "notes": []}
    nights = [bench_night(f"2026110{i + 1}", "a" * 40, {**case, "tlx_tflops": v}) for i, v in enumerate([100, 80, 80])]
    nights.append({**bench_night("20261104", "a" * 40), "ops": {}})
    p = dash.page_data({"b200": nights})["platforms"]["b200"]
    assert p["ops"] == {}
    row = p["episodes"][0]["rows"][0]
    assert p["episode_cases"]["mm"][row["case"]][3] == case["key"]
    assert row["last"] == 2 and row["recovered"] is None


def test_archive_preserves_same_day_attempts_and_rejects_mismatched_overwrite(tmp_path, monkeypatch):
    shards = {}
    q4_tag = f"{dash.ARCHIVE_TAG}-2026-q4"

    def fake_sh(*cmd):
        if cmd[:2] == ("gh", "api") and f"/releases/tags/{dash.ARCHIVE_TAG}-" in cmd[2]:
            tag = cmd[2].rsplit("/", 1)[-1]
            if tag not in shards:
                raise subprocess.CalledProcessError(1, cmd, stderr="Not Found")
            return json.dumps({
                "assets": [{"id": i, "name": n, "digest": f"sha256:{dash.hashlib.sha256(b).hexdigest()}"}
                           for i, (n, b) in enumerate(sorted(shards[tag].items()), 1)]
            })
        if cmd[:3] == ("gh", "release", "create") and cmd[3].startswith(f"{dash.ARCHIVE_TAG}-"):
            shards.setdefault(cmd[3], {})
            return ""
        if cmd[:3] == ("gh", "release", "upload") and cmd[3].startswith(f"{dash.ARCHIVE_TAG}-"):
            tag, path = cmd[3], cmd[4]
            name = os.path.basename(path)
            if "--clobber" not in cmd and name in shards[tag]:
                raise AssertionError(f"clobbered immutable asset {name}")
            shards[tag][name] = open(path, "rb").read()
            return ""
        if cmd[:3] == ("gh", "release", "download") and cmd[3].startswith(f"{dash.ARCHIVE_TAG}-"):
            tag = cmd[3]
            name = cmd[cmd.index("--pattern") + 1]
            target = cmd[cmd.index("--dir") + 1]
            open(os.path.join(target, name), "wb").write(shards[tag][name])
            return ""
        raise AssertionError(cmd)

    monkeypatch.setattr(dash, "sh", fake_sh)
    first = tmp_path / "attempt1.json"
    second = tmp_path / "attempt2.json"
    first.write_text(json.dumps({**bench_night("20261214", "a" * 40, timed("x", 99)), "schema": 2}))
    second.write_text(json.dumps({**bench_night("20261214", "a" * 40, timed("x", 100)), "schema": 2}))

    dash.archive(SimpleNamespace(summary=str(first), run_id="100", run_attempt="1", no_canonical=False))
    dash.archive(SimpleNamespace(summary=str(second), run_id="100", run_attempt="2", no_canonical=False))
    dash.archive(SimpleNamespace(summary=str(second), run_id="100", run_attempt="2", no_canonical=False))
    with pytest.raises(SystemExit):
        dash.archive(SimpleNamespace(summary=str(first), run_id="100", run_attempt="2", no_canonical=False))

    names = sorted(shards[q4_tag])
    assert "20261214.b200.run100.attempt1.json" in names
    assert "20261214.b200.run100.attempt2.json" in names
    canonical = json.loads(shards[q4_tag]["canonical.b200.2026-q4.json"])
    assert canonical["20261214"]["asset"] == "20261214.b200.run100.attempt2.json"


def test_prune_refuses_unverified_or_corrupt_archive_and_prunes_verified_stale_nights(monkeypatch):
    hot_bytes = {
        "20260930.h100.json": b'{"date":"20260930","v":0}',
        "20261001.h100.json": b'{"date":"20261001","v":1}',
        "20261002.h100.json": b'{"date":"20261002","v":2}',
    }
    sha = lambda b: dash.hashlib.sha256(b).hexdigest()
    shards = {}
    deleted = []

    def fake_sh(*cmd):
        if cmd[:2] == ("gh", "api") and cmd[2].endswith(f"/releases/tags/{dash.TAG}"):
            return json.dumps({
                "assets": [{"id": i, "name": n, "digest": f"sha256:{sha(b)}"}
                           for i, (n, b) in enumerate(sorted(hot_bytes.items()), 10)]
            })
        if cmd[:2] == ("gh", "api") and f"/releases/tags/{dash.ARCHIVE_TAG}-" in cmd[2]:
            tag = cmd[2].rsplit("/", 1)[-1]
            if tag not in shards:
                raise subprocess.CalledProcessError(1, cmd, stderr="Not Found")
            return json.dumps({
                "assets": [{"id": i, "name": n, "digest": f"sha256:{sha(b)}"}
                           for i, (n, b) in enumerate(sorted(shards[tag].items()), 100)]
            })
        if cmd[:4] == ("gh", "api", "-X", "DELETE"):
            deleted.append(int(cmd[4].rsplit("/", 1)[-1]))
            return ""
        raise AssertionError(cmd)

    monkeypatch.setattr(dash, "sh", fake_sh)
    with pytest.raises(SystemExit):
        dash.prune(SimpleNamespace(keep=2))
    assert deleted == []

    q3_tag = f"{dash.ARCHIVE_TAG}-2026-q3"
    archived_name = "20260930.h100.run1.attempt1.json"
    shards[q3_tag] = {archived_name: b"corrupt"}
    with pytest.raises(SystemExit):
        dash.prune(SimpleNamespace(keep=2))
    assert deleted == []

    shards[q3_tag][archived_name] = hot_bytes["20260930.h100.json"]
    dash.prune(SimpleNamespace(keep=2))
    assert deleted == [10]


def test_read_archive_replays_over_60_nights_while_hot_read_stays_bounded(tmp_path):
    hot = tmp_path / "hot"
    arch = tmp_path / "archive"
    hot.mkdir()
    arch.mkdir()
    canonical = {}
    for i in range(65):
        date = f"2026{10 + i // 30:02d}{1 + i % 30:02d}"
        night = {**bench_night(date, "a" * 40, timed("x", 100 - i * 0.1)), "platform": "h100", "schema": 2}
        name = dash.archive_asset_name(date, "h100", i + 1, 1)
        (arch / name).write_text(json.dumps(night))
        canonical[date] = {"asset": name, "sha256": dash.file_sha256(arch / name)}
        if i >= 5:
            (hot / f"{date}.h100.json").write_text(json.dumps(night))
    alt = {**bench_night("20261001", "a" * 40, timed("x", 95)), "platform": "h100", "schema": 2}
    (arch / dash.archive_asset_name("20261001", "h100", 1, 2)).write_text(json.dumps(alt))
    (arch / dash.canonical_name("h100", "2026-q4")).write_text(json.dumps(canonical))

    assert len(dash.read_summaries(str(hot))["h100"]) == 60
    replayed = dash.read_archive(str(arch))["h100"]
    assert len(replayed) == 65
    assert replayed[0]["ops"]["mm"]["cases"][0]["tlx_tflops"] == 100
    assert len(dash.read_archive(str(arch), all_attempts=True)["h100"]) == 66


def test_backfill_archives_legacy_summaries_without_fabricating_run_ids_and_unblocks_prune(tmp_path, monkeypatch):
    hot_assets = {
        "20260930.h100.json":
        json.dumps({**bench_night("20260930", "a" * 40, timed("x", 90)), "platform": "h100", "schema": 2}).encode(),
        "20261001.h100.json":
        json.dumps({**bench_night("20261001", "b" * 40, timed("x", 95)), "platform": "h100", "schema": 2}).encode(),
    }
    sha = lambda b: dash.hashlib.sha256(b).hexdigest()
    q3_tag = f"{dash.ARCHIVE_TAG}-2026-q3"
    q4_tag = f"{dash.ARCHIVE_TAG}-2026-q4"
    # Pre-seed 20261001 as an already-archived run/attempt with no canonical entry yet (e.g. archive --no-canonical).
    shards = {q4_tag: {"20261001.h100.run200.attempt1.json": hot_assets["20261001.h100.json"]}}
    hot_downloads = []
    deleted = []

    def fake_sh(*cmd):
        if cmd[:2] == ("gh", "api") and cmd[2].endswith(f"/releases/tags/{dash.TAG}"):
            return json.dumps({
                "assets": [{
                    "id": i,
                    "name": n,
                    # Omit GitHub digest on 20260930 to verify backfill no-redownload and prune fallback.
                    "digest": None if n == "20260930.h100.json" else f"sha256:{sha(b)}",
                } for i, (n, b) in enumerate(sorted(hot_assets.items()), 10)]
            })
        if cmd[:2] == ("gh", "api") and f"/releases/tags/{dash.ARCHIVE_TAG}-" in cmd[2]:
            tag = cmd[2].rsplit("/", 1)[-1]
            if tag not in shards:
                raise subprocess.CalledProcessError(1, cmd, stderr="Not Found")
            return json.dumps({
                "assets": [{"id": i, "name": n, "digest": f"sha256:{sha(b)}"}
                           for i, (n, b) in enumerate(sorted(shards[tag].items()), 100)]
            })
        if cmd[:3] == ("gh", "release", "create") and cmd[3].startswith(f"{dash.ARCHIVE_TAG}-"):
            shards.setdefault(cmd[3], {})
            return ""
        if cmd[:3] == ("gh", "release", "download"):
            tag = cmd[3]
            name = cmd[cmd.index("--pattern") + 1]
            target = cmd[cmd.index("--dir") + 1]
            if tag == dash.TAG:
                hot_downloads.append(name)
            src = hot_assets if tag == dash.TAG else shards[tag]
            open(os.path.join(target, name), "wb").write(src[name])
            return ""
        if cmd[:3] == ("gh", "release", "upload") and cmd[3].startswith(f"{dash.ARCHIVE_TAG}-"):
            tag, path = cmd[3], cmd[4]
            name = os.path.basename(path)
            if "--clobber" not in cmd and name in shards[tag]:
                raise AssertionError(f"clobbered {name}")
            shards[tag][name] = open(path, "rb").read()
            return ""
        if cmd[:4] == ("gh", "api", "-X", "DELETE"):
            deleted.append(int(cmd[4].rsplit("/", 1)[-1]))
            return ""
        raise AssertionError(cmd)

    monkeypatch.setattr(dash, "sh", fake_sh)
    dash.backfill(SimpleNamespace(dry_run=True))
    assert q3_tag not in shards and list(shards[q4_tag]) == ["20261001.h100.run200.attempt1.json"]

    dash.backfill(SimpleNamespace(dry_run=False))
    expected_q3 = dash.legacy_archive_asset_name("20260930", "h100", sha(hot_assets["20260930.h100.json"]))
    assert expected_q3 in shards[q3_tag]
    canonical_q3 = json.loads(shards[q3_tag]["canonical.h100.2026-q3.json"])
    assert canonical_q3["20260930"]["legacy"] is True and "run_id" not in canonical_q3["20260930"]

    # Re-running backfill must not re-download even the digest-less hot asset.
    hot_downloads.clear()
    dash.backfill(SimpleNamespace(dry_run=False))
    assert hot_downloads == []

    # Already-archived 20261001 must NOT get a duplicate legacy asset and must preserve run_id/run_attempt provenance.
    assert not any(".legacy." in n for n in shards[q4_tag])
    canonical_q4 = json.loads(shards[q4_tag]["canonical.h100.2026-q4.json"])
    assert canonical_q4["20261001"]["asset"] == "20261001.h100.run200.attempt1.json"
    assert canonical_q4["20261001"]["run_id"] == "200" and canonical_q4["20261001"]["run_attempt"] == "1"

    # Downloading both quarterly shards into one directory replays cleanly with zero duplicates and satisfies prune
    # even if canonical later advances to a newer attempt.
    for assets in shards.values():
        for n, b in assets.items():
            (tmp_path / n).write_bytes(b)
    assert len(dash.read_archive(str(tmp_path))["h100"]) == 2
    assert len(dash.read_archive(str(tmp_path), all_attempts=True)["h100"]) == 2
    canonical_q3["20260930"] = {"asset": "20260930.h100.run99.attempt2.json", "sha256": "0" * 64}
    shards[q3_tag]["canonical.h100.2026-q3.json"] = json.dumps(canonical_q3).encode()
    dash.prune(SimpleNamespace(keep=1))
    assert deleted == [10]


def test_push_runs_preserve_identity_and_do_not_enter_nightly_history(tmp_path, monkeypatch):
    write_event_night(tmp_path, "h100", "20261209", "a" * 40, event_case("one"), event_case("two"))
    branch = "release/15.12.x"

    def write_push(run, attempt, timestamp, value, *, platform="h100", line=branch):
        date = timestamp[:10].replace("-", "")
        row = bench_night(date, f"{run:02x}" * 20, event_case("two", value), event_case("one", 70))
        row.update(schema=2, platform=platform, branch=line, run_id=run, run_attempt=attempt, timestamp=timestamp,
                   ci={"run": f"https://github.com/facebookexperimental/triton/actions/runs/{run}"})
        (tmp_path / f"push.{run}.{attempt}.{platform}.json").write_text(json.dumps(row))
        return row

    # Timestamp wins over run ID. Tied timestamps use numeric IDs, not filename order.
    write_push(12, 1, "2026-12-09T11:00:00Z", 15)
    write_push(9, 1, "2026-12-09T12:00:00Z", 25)
    write_push(13, 1, "2026-12-10T00:00:00Z", 30)
    write_push(12, 1, "2026-12-09T11:00:00Z", 40, platform="b200")
    write_push(14, 1, "2026-12-09T13:00:00Z", 50, line="release/15.11.x")
    write_push(11, 2, "2026-12-09T12:00:00Z", 11)
    row = write_push(11, 1, "2026-12-09T12:00:00Z", 10)
    row["run_attempt"] = 3
    row["ops"]["mm"]["cases"][0]["notes"] = None
    (tmp_path / "push.11.3.h100.json").write_text(json.dumps(row))
    row.update(run_attempt=4, ops={"mm": {"cases": []}})
    (tmp_path / "push.11.4.h100.json").write_text(json.dumps(row))
    main = dash.read_summaries(tmp_path)
    assert len(main["h100"]) == 1
    pushes = dash.read_push_summaries(tmp_path)
    data = dash.branch_data(main, pushes)
    assert [(r["run_id"], r["run_attempt"]) for r in pushes[branch]["h100"]] == [(12, 1), (9, 1), (11, 2), (13, 1)]
    push = data[branch]["H100"]["runs"]
    assert [(r["id"], r["sha"]) for r in push] == [("11.2", "0b" * 20), ("13.1", "0d" * 20)]
    assert push[0]["ci"]["run"].endswith("/runs/11/attempts/2")
    assert data[branch]["B200"]["runs"][0]["id"] == "12.1"
    assert data["release/15.11.x"]["H100"]["runs"][0]["id"] == "14.1"
    keys = data["main"]["H100"]["keys"]["mm fwd"]["caseKeys"]
    index = next(i for i, key in keys.items() if key == "mm/sm100/two")
    assert [r["ops"]["mm fwd"][index][0] for r in push] == [11, 30]

    def download(*args):
        if args[1] == "api":
            return "tlx-ops-push-15.12.x-2026-12\n"
        tag, target = args[3], args[args.index("--dir") + 1]
        if tag == dash.TAG:
            shutil.copy(tmp_path / "20261209.h100.json", target)
            (tmp_path / "annotations.json").write_text("[]")
            shutil.copy(tmp_path / "annotations.json", target)
        else:
            assert tag == "tlx-ops-push-15.12.x-2026-12"
            for path in tmp_path.glob("push.*"):
                shutil.copy(path, target)
        return ""

    monkeypatch.setattr(dash, "sh", download)
    site = tmp_path / "site"
    dash.render(SimpleNamespace(source=None, outdir=str(site)))
    payload = json.JSONDecoder().raw_decode((site / "index.html").read_text().split("const RAW = ", 1)[1])[0]
    assert payload["branches"] == data

    # A busy day consumes one of the 60 dates, regardless of how many pushes it had.
    for i in range(1, 60):
        date = dt.date(2026, 12, 9) - dt.timedelta(days=i)
        write_push(100 + i, 1, f"{date}T12:00:00Z", 100)
    history = dash.branch_data(main, dash.read_push_summaries(tmp_path))[branch]["H100"]["runs"]
    assert len(history) == 60 and history[0]["id"] == "158.1"


def test_history_uses_only_prior_reliable_measurements_from_the_same_timing_regime():
    nights = []
    for i, value in enumerate([100, 99, 101, 160, 135, 250, 120, 80], 1):
        case = event_case("one", value)
        if value == 160:
            case.update(status="pip", notes=["CV 6% over the 3% limit"])
        night = bench_night(f"202612{i:02}", "a" * 40, case, timing={"replicates": 2 if value == 250 else 1})
        night["cache_flush"] = "read" if value == 80 else "write"
        nights.append(night)
    runs = dash.branch_data({"b200": nights}, {})["main"]["B200"]["runs"]
    guides = [r["ops"]["mm fwd"]["0"][5:] for r in runs]
    assert guides == [[None, None]] * 3 + [[100, 100], [100, 100], [None, None], [101, 101], [None, None]]
