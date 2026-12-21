import inspect
import json
import os
import pathlib
import sys

import pytest
import triton

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _harness import (COLD_COMPILE_CAP_S, DEFAULT_REPLICATES, DEFAULT_WARMUP_ITERS, MAX_CLOCK_IDR, MAX_CV,
                      MAX_REPLICATE_DEVIATION, MIN_TOTAL_SAMPLES, MIN_SPEEDUP, SCHEMA_VERSION, Case, ClockTrace,
                      CompileStat, GpuState, Result, Status, artifact, decode_event_reasons, fresh_triton_cache,
                      parse_cpulist, reject_outliers_iqr, relative_interdecile_range, require_schema,
                      resolve_warmup_and_rep, summarize, to_tflops)

# --------------------------------------------------------------------------
# measure: sizing the window
# --------------------------------------------------------------------------


def test_resolve_warmup_and_rep_scales_with_kernel_cost():
    # Sub-millisecond and few-millisecond kernels share the short window.
    assert resolve_warmup_and_rep(None, None, 0.05) == (25, 100)
    assert resolve_warmup_and_rep(None, None, 8.0) == (25, 100)
    # A slow kernel needs a much longer window or the sample count collapses.
    assert resolve_warmup_and_rep(None, None, 50.0) == (3000, 3000)


def test_resolve_warmup_and_rep_explicit_wins():
    assert resolve_warmup_and_rep(7, 11, 0.05) == (7, 11)
    assert resolve_warmup_and_rep(7, None, 50.0) == (7, 3000)


def test_warmup_is_an_iteration_count_not_a_duration():
    assert DEFAULT_WARMUP_ITERS == 100
    # The estimate table is still reachable, but only via auto_window=True.
    assert resolve_warmup_and_rep(None, None, 1.0) == (25, 100)


def test_one_replicate_by_default_and_the_quota_binds_directly():
    from _harness import window_for

    assert DEFAULT_REPLICATES == 1
    assert MIN_TOTAL_SAMPLES == 500
    assert window_for(1.0, DEFAULT_REPLICATES) == 500.0  # 500 samples of a 1ms kernel
    assert window_for(0.01, DEFAULT_REPLICATES) == 200.0  # floor still guards fast kernels


def test_p99_needs_the_quota_to_be_worth_printing():
    from _harness import percentiles

    at_100 = percentiles(list(range(100)), (50, 95, 99))
    assert at_100 == (49, 94, 98)  # p99 is the second-largest of 100: one observation
    at_500 = percentiles(list(range(500)), (50, 95, 99))
    assert at_500 == (249, 474, 494)  # p99 is now five samples deep


def test_single_replicate_reports_deviation_as_unmeasured():
    stat = summarize([[1.0, 2.0, 3.0] * 40], remove_outliers=False)
    assert stat.replicates == 1
    assert stat.rel_max_deviation is None
    assert stat.cv > 0


# --------------------------------------------------------------------------
# measure: outlier rejection and dispersion
# --------------------------------------------------------------------------


def test_reject_outliers_drops_the_spike_and_keeps_order():
    data = [10.0, 10.1, 9.9, 10.2, 400.0, 10.0, 9.8]
    kept = reject_outliers_iqr(data)
    assert 400.0 not in kept
    assert kept == [10.0, 10.1, 9.9, 10.2, 10.0, 9.8]


def test_reject_outliers_leaves_tiny_samples_alone():
    # Quartiles of three points are meaningless; rejecting there would throw
    # away real data rather than noise.
    assert reject_outliers_iqr([1.0, 50.0, 2.0]) == [1.0, 50.0, 2.0]


def test_summarize_rejects_outliers_before_summarizing():
    stat = summarize([10.0, 10.0, 10.0, 10.0, 10.5, 9.5, 400.0])
    assert stat.n_raw == 7
    assert stat.n_kept == 6
    assert stat.p50 == 10.0
    assert stat.max == 10.5


def test_dispersion_survives_outlier_rejection():
    stat = summarize([10.0, 12.0, 8.0, 11.0, 9.0, 10.5, 9.5, 11.5, 8.5])
    assert stat.n_kept == stat.n_raw
    assert stat.cv > 0.10


def test_between_run_deviation_is_not_within_run_dispersion():
    wide_but_reproducible = [[9.0, 10.0, 11.0] * 40, [9.0, 10.0, 11.0] * 40, [9.0, 10.0, 11.0] * 40]
    stat = summarize(wide_but_reproducible, remove_outliers=False)
    assert stat.replicates == 3
    assert stat.cv > 0.05  # each run is wide
    assert stat.rel_max_deviation == pytest.approx(0.0)  # but they agree exactly


def test_between_run_deviation_catches_a_drifting_machine():
    drifting = [[10.0] * 120, [10.6] * 120, [11.2] * 120]
    stat = summarize(drifting, remove_outliers=False)
    assert stat.rel_idr > 0.05  # pooled, so the drift shows here too
    assert stat.rel_max_deviation == pytest.approx(0.06, abs=0.005)


def test_rel_idr_is_a_decile_width_not_an_extreme():
    times = [10.0] * 200 + [30.0]
    stat = summarize(times, remove_outliers=False)
    assert (stat.max - stat.p50) / stat.p50 == pytest.approx(2.0)
    assert stat.rel_idr == pytest.approx(0.0)


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])


# --------------------------------------------------------------------------
# measure: percentiles and the tail
# --------------------------------------------------------------------------


def test_percentiles_are_observed_samples_not_interpolations():
    from _harness import percentiles

    values = [1.0] * 98 + [5.0, 9.0]
    p50, p90, p99 = percentiles(values)
    assert (p50, p90, p99) == (1.0, 1.0, 5.0)
    assert all(v in values for v in (p50, p90, p99))


def test_summarize_reports_the_tail():
    stat = summarize([[1.0] * 98 + [5.0, 9.0]] * 3, remove_outliers=False)
    assert stat.p50 == 1.0
    assert stat.p99 == 5.0
    assert stat.p99 / stat.p50 == 5.0


# --------------------------------------------------------------------------
# measure: TFLOP/s is the measured unit, not a rendering of one
# --------------------------------------------------------------------------


def test_to_tflops_inverts_per_sample():
    assert to_tflops([1.0, 2.0, 4.0], flop_count=1e12) == [1000.0, 500.0, 250.0]


def test_to_tflops_drops_nonpositive_samples():
    assert to_tflops([1.0, 0.0, -1.0, 2.0], flop_count=1e12) == [1000.0, 500.0]


def test_conversion_is_per_sample_so_the_tail_is_not_flattened():
    latencies = [1.0] * 98 + [5.0, 9.0]
    stat = summarize([to_tflops(latencies, flop_count=1e12)], remove_outliers=False)
    assert stat.min == pytest.approx(1000 / 9)  # the 9 ms iteration
    assert stat.p50 == pytest.approx(1000.0)


def test_throughput_percentiles_ascend_so_p99_is_the_best_case():
    latencies = [10.0] * 90 + [9.0] * 10  # ten fast iterations
    stat = summarize([to_tflops(latencies, flop_count=1e12)], remove_outliers=False)
    assert stat.p50 < stat.p95 <= stat.p99
    assert stat.p99 == pytest.approx(1000 / 9)  # the fast ones
    assert stat.min == pytest.approx(100.0)  # the slow ones


def test_summarize_records_its_unit():
    assert summarize([1.0, 2.0]).unit == "tflops"
    assert summarize([1.0, 2.0], unit="ms").unit == "ms"


# --------------------------------------------------------------------------
# contract: cases, statuses, the artifact
# --------------------------------------------------------------------------


def test_case_key_is_stable_and_readable():
    case = Case(op="mm", arch="sm100", dtype="float16", shape=(1024, 2048, 512, True, False))
    assert case.key == "mm/sm100/float16/1024x2048x512xTruexFalse"


def test_status_vocabulary_is_exactly_the_four_documented():
    assert {s.value for s in Status} == {"ok", "pip", "noisy", "error"}


def test_only_a_broken_or_wrong_kernel_fails_the_run():
    from _harness.report import FAILING

    assert set(FAILING) == {Status.ERROR}


def test_diagnostic_reference_reports_speedup_without_enforcing_the_floor():
    from _harness.verdict import judge

    result = judge(_case(), summarize([100.0]), summarize([1000.0]), reference_gate=False)
    assert result.speedup == pytest.approx(0.1)
    assert result.status == Status.OK


def test_artifact_is_json_serializable_and_versioned():
    case = Case(op="mm", arch="sm100", dtype="float16", shape=(256, 256, 256, True, True))
    result = Result(case=case, status=Status.OK, tlx=summarize([1.0, 1.1, 0.9]), speedup=1.2)
    doc = json.loads(json.dumps(artifact([result], env={"gpu": "B200"})))
    assert doc["schema_version"] == SCHEMA_VERSION
    assert doc["results"][0]["case"]["key"] == case.key
    assert doc["results"][0]["status"] == "ok"
    assert doc["results"][0]["ref"] is None
    # Schema 2: the throughput lives in the Stat and only there.
    assert doc["results"][0]["tlx"]["unit"] == "tflops"
    assert "tlx_tflops" not in doc["results"][0]


def test_require_schema_rejects_other_versions():
    doc = artifact([], env={})
    assert require_schema(doc) is doc
    with pytest.raises(ValueError, match="schema_version 3"):
        require_schema({**doc, "schema_version": 3})
    with pytest.raises(ValueError, match="schema_version None"):
        require_schema({"results": []})


def test_report_groups_notes_after_the_table(tmp_path):
    from _harness import report

    pip = Result(case=_case(), status=Status.PIP, notes=["speedup 0.746x is under the 0.9x floor"])
    noisy_case = Case(op="mm", arch="gfx942", dtype="float16", shape=(2048, 1024, 512, True, True))
    noisy = Result(case=noisy_case, status=Status.NOISY, notes=["CV 4.2% over the 3% limit"])

    rendered = report.render([pip, noisy], {}, tmp_path / "mm.json")
    table_text, footer = rendered.split("\n\n", 1)

    assert "speedup 0.746x is under" not in table_text
    assert "CV 4.2% over" not in table_text
    artifact_at = footer.index("artifact:")
    summary_at = footer.index("1 PIP, 1 noisy")
    noisy_at = footer.index("Noisy data:")
    issues_at = footer.index("Issues:")
    assert artifact_at < summary_at < noisy_at < issues_at
    assert "CV 4.2% over the 3% limit" in footer[noisy_at:issues_at]
    assert "speedup 0.746x is under the 0.9x floor" in footer[issues_at:]


# --------------------------------------------------------------------------
# verdict: the four statuses
# --------------------------------------------------------------------------


def _stat(cv=0.0, mean=1.0):
    from _harness.contract import Stat

    return Stat(mean=mean, cv=cv, p50=mean, p95=mean, p99=mean, min=mean, max=mean, rel_max_deviation=0.0, rel_idr=0.0,
                replicates=5, n_kept=1000, n_raw=1000)


def _case():
    return Case(op="mm", arch="gfx942", dtype="float16", shape=(1024, 1024, 1024, True, True))


def test_gate_thresholds_are_the_documented_ones():
    assert MAX_CV == 0.03
    assert MIN_SPEEDUP == 0.9
    assert COLD_COMPILE_CAP_S == 120.0
    # rel_max_deviation is still computed and still in the artifact, but it is a
    # diagnostic now -- the README makes CV the gate.
    assert MAX_REPLICATE_DEVIATION == 0.02


def test_wrong_answer_outranks_every_perf_claim():
    from _harness import verdict

    # Fast enough to pass on speed, and perfectly steady -- but wrong.
    r = verdict.judge(_case(), _stat(mean=2.0), _stat(mean=1.0), correct=False, accuracy_note="49.9% of elements wrong")
    assert r.status is Status.ERROR
    assert "49.9%" in r.notes[0]


def test_pip_outranks_noisy_so_a_slow_shape_is_never_hidden_by_jitter():
    from _harness import verdict

    r = verdict.judge(_case(), _stat(cv=0.10, mean=1.0), _stat(mean=10.0), correct=True)
    assert r.status is Status.PIP
    assert r.speedup < MIN_SPEEDUP
    # The softness of the number is still reported, just not as the verdict.
    assert any("CV" in n for n in r.notes)


def test_noisy_decides_only_among_cases_that_are_otherwise_fine():
    from _harness import verdict

    r = verdict.judge(_case(), _stat(cv=0.10, mean=1.0), _stat(mean=1.0), correct=True)
    assert r.status is Status.NOISY


def test_compile_cap_outranks_noisy_because_it_is_a_separate_pass():
    from _harness import verdict
    from _harness.compile import CompileStat

    over = CompileStat(t_cold_s=300.0, cap_s=COLD_COMPILE_CAP_S)
    r = verdict.judge(_case(), _stat(cv=0.10, mean=1.0), _stat(mean=1.0), compile_stat=over, correct=True)
    assert r.status is Status.PIP
    assert "300s" in r.notes[0]


def test_speedup_is_a_throughput_ratio_so_above_one_is_still_faster():
    from _harness import verdict

    r = verdict.judge(_case(), _stat(mean=1200.0), _stat(mean=1000.0), correct=True)
    assert r.speedup == pytest.approx(1.2)


def test_pip_fires_on_the_absolute_speedup_floor():
    from _harness import verdict

    slow = verdict.judge(_case(), _stat(mean=0.5), _stat(mean=1.0), correct=True)  # 0.5x
    assert slow.status is Status.PIP
    fast = verdict.judge(_case(), _stat(mean=1.0), _stat(mean=1.0), correct=True)  # 1.0x
    assert fast.status is Status.OK


def test_pip_fires_on_the_compile_cap_even_when_the_kernel_is_fast():
    from _harness import verdict

    over = CompileStat(t_cold_s=300.0, cap_s=COLD_COMPILE_CAP_S)
    r = verdict.judge(_case(), _stat(mean=2.0), _stat(mean=1.0), compile_stat=over, correct=True)
    assert r.status is Status.PIP
    assert "300s" in r.notes[0]


def test_judging_reads_nothing_from_disk():
    import ast
    import inspect

    from _harness import verdict

    # Strip docstrings first: the module explains at length why there is no
    # baseline, and matching that prose would be matching the opposite of what
    # this test is for.
    tree = ast.parse(inspect.getsource(verdict))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node):
            node.body = node.body[1:]
    code = ast.unparse(tree)
    for stateful in ("open(", "pathlib", "json", "baseline", "Path"):
        assert stateful not in code, f"verdict.py must stay stateless; found {stateful!r}"


# --------------------------------------------------------------------------
# compile: the cold-compile guard
# --------------------------------------------------------------------------


def test_over_cap():
    assert CompileStat(t_cold_s=119.0).over_cap is False
    assert CompileStat(t_cold_s=121.0).over_cap is True
    # Measured: tlx.ops.mm at space="full", 1024^3, on B200.
    assert CompileStat(t_cold_s=284.6, n_compiles=350, n_configs=348).over_cap is True


def test_to_dict_carries_the_diagnostic_counts():
    d = CompileStat(t_cold_s=284.6, n_compiles=350, n_configs=348).to_dict()
    assert d == {"t_cold_s": 284.6, "n_compiles": 350, "n_configs": 348, "cap_s": 120.0, "over_cap": True}


def test_fresh_triton_cache_restores_both_knob_and_env():
    before_knob = triton.knobs.cache.dir
    before_env = os.environ.get("TRITON_CACHE_DIR")
    with fresh_triton_cache() as tmp:
        assert triton.knobs.cache.dir == tmp
        assert os.environ["TRITON_CACHE_DIR"] == tmp
        assert os.path.isdir(tmp)
    assert triton.knobs.cache.dir == before_knob
    assert os.environ.get("TRITON_CACHE_DIR") == before_env
    assert not os.path.exists(tmp)


def test_fresh_triton_cache_restores_after_an_exception():
    before = triton.knobs.cache.dir
    try:
        with fresh_triton_cache():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert triton.knobs.cache.dir == before


# --------------------------------------------------------------------------
# denoise: environment verification
#
# The GPU readings below were all taken from a B200 on devgpu006 -- unmanaged,
# under ``third_party/tlx/denoise.sh``, and under sustained load -- so these
# tests pin the decision logic against hardware that was observed rather than
# against invented numbers.
# --------------------------------------------------------------------------


def test_decode_event_reasons():
    assert decode_event_reasons(0x1) == ["gpu_idle"]
    assert decode_event_reasons(0x4) == ["sw_power_cap"]
    assert decode_event_reasons(0x44) == ["hw_thermal_slowdown", "sw_power_cap"]
    assert decode_event_reasons(0x0) == []


def test_sw_power_cap_is_not_degrading():
    from _harness.denoise import DEGRADING_REASONS

    assert not DEGRADING_REASONS & 0x4
    assert not DEGRADING_REASONS & 0x1  # gpu_idle says nothing about the window
    assert DEGRADING_REASONS & 0x40  # hw_thermal_slowdown does count
    assert DEGRADING_REASONS & 0x8  # hw_slowdown too


def test_no_clock_lock_check_exists():
    import _harness

    assert not hasattr(_harness, "clocks_locked")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0-3", {0, 1, 2, 3}),
        ("0,2,4", {0, 2, 4}),
        ("0-2,8", {0, 1, 2, 8}),
        # The real node0 cpulist from devgpu006.
        ("0-95,192-287", set(range(0, 96)) | set(range(192, 288))),
        ("", set()),
    ],
)
def test_parse_cpulist(text, expected):
    assert parse_cpulist(text) == expected


def test_gpu_state_to_dict_expands_reason_names():
    state = GpuState(available=True, sm_clock_mhz=1845, max_sm_clock_mhz=1965, event_reasons=0x4)
    d = state.to_dict()
    assert d["event_reason_names"] == ["sw_power_cap"]
    assert d["sm_clock_mhz"] == 1845


def test_gpu_state_unknown_without_nvidia_smi():
    assert GpuState(available=False).event_reason_names == []


def test_relative_interdecile_range_ignores_the_idle_ramp():
    steady = [830] * 110
    ramp = [990, 985, 970, 950, 900]
    values = ramp + steady
    assert (max(values) - min(values)) / 830 > 0.15  # what min/max would have said
    assert relative_interdecile_range(values) < MAX_CLOCK_IDR


def test_relative_interdecile_range_still_sees_real_movement():
    drifting = list(range(700, 1000, 3))  # a card sliding across the window
    assert relative_interdecile_range(drifting) > MAX_CLOCK_IDR


def test_relative_interdecile_range_degrades_to_min_max_on_tiny_samples():
    assert relative_interdecile_range([100, 110], median=100) == pytest.approx(0.1)
    assert relative_interdecile_range([]) is None


def test_clock_trace_stability():
    ramping = ClockTrace(samples=21, min_mhz=802, median_mhz=832, max_mhz=990, rel_idr=0.23)
    assert ramping.stable is False

    steady = ClockTrace(samples=120, min_mhz=828, median_mhz=832, max_mhz=990, rel_idr=0.014)
    assert steady.rel_idr < MAX_CLOCK_IDR
    assert steady.stable is True


def test_clock_trace_degradation_overrides_a_tight_spread():
    trace = ClockTrace(samples=100, min_mhz=828, median_mhz=832, max_mhz=840, rel_idr=0.01,
                       reasons=("hw_thermal_slowdown", ), degrading=("hw_thermal_slowdown", ))
    assert trace.stable is False


def test_clock_trace_unknown_without_samples():
    assert ClockTrace(samples=0).stable is None
    assert ClockTrace(samples=0).to_dict()["stable"] is None


def test_amd_sysfs_gfx1250_identity(tmp_path, monkeypatch):
    from _harness import denoise

    nodes = tmp_path / "nodes"
    node = nodes / "2"
    node.mkdir(parents=True)
    (node / "properties"
     ).write_text("simd_count 1024\nvendor_id 4098\ndevice_id 30145\nunique_id 1234\nlocation_id 256\ndomain 1\n")
    pci = tmp_path / "pci"
    device = pci / "0001:01:00.0"
    device.mkdir(parents=True)
    (device / "mem_info_vram_used").write_text(str(3 * 1024**2))
    monkeypatch.setattr(denoise, "_KFD_NODES", str(nodes))
    monkeypatch.setattr(denoise, "_PCI_DEVICES", str(pci))
    found = denoise._amd_sysfs_devices()
    assert len(found) == 1
    assert found[0].arch == "gfx1250"
    assert found[0].uuid == "GPU-00000000000004d2"
    assert found[0].pci_bus == "0001:01:00.0"
    assert found[0].memory_used_mib == 3
    # Architecture identity does not imply a product-specific power setting.
    assert found[0].power_target_w is None


def test_power_target_matches_the_part():
    from _harness.denoise import AMD, NVIDIA, Device

    assert Device(NVIDIA, 0, "NVIDIA B200").power_target_w == 750
    assert Device(NVIDIA, 0, "NVIDIA H100 80GB HBM3").power_target_w == 700
    assert Device(NVIDIA, 0, "NVIDIA GB200").power_target_w == 1200
    assert Device(AMD, 0, "MI350X").power_target_w == 1000
    assert Device(AMD, 0, "MI355X").power_target_w == 1400
    # Unknown parts get no target rather than a guessed one; the governor then
    # leaves the card's own limit alone.
    assert Device(NVIDIA, 0, "NVIDIA L4").power_target_w is None


def test_visibility_variable_follows_the_vendor():
    from _harness.denoise import AMD, NVIDIA, Device

    assert Device(NVIDIA, 2, "NVIDIA B200").visibility_env == "CUDA_VISIBLE_DEVICES"
    assert Device(AMD, 2, "MI350X").visibility_env == "ROCR_VISIBLE_DEVICES"


def test_pin_by_uuid_never_by_smi_index(monkeypatch):
    from _harness.denoise import AMD, NVIDIA, Device

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    assert Device(NVIDIA, 2, "NVIDIA B200", uuid="GPU-abc").pin()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-abc"

    # denoise.sh exports HIP_VISIBLE_DEVICES=4; HIP would apply it on top of the
    # ROCR pin and see no GPU at all.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    assert not Device(AMD, 2, "MI350X").pin()
    assert Device(AMD, 2, "MI350X", uuid="GPU-46c1d72dcdc11989").pin()
    assert os.environ["ROCR_VISIBLE_DEVICES"] == "GPU-46c1d72dcdc11989"
    assert "HIP_VISIBLE_DEVICES" not in os.environ and "CUDA_VISIBLE_DEVICES" not in os.environ


# rocminfo lists GPU agents in a different order from rocm-smi's cards, as on a
# real MI350 host, so matching by position instead of PCI bus picks the wrong GPU.
_ROCM_SMI_VRAM_BUS = """device,PCI Bus,VRAM Total Memory (B),VRAM Total Used Memory (B)
card0,0000:08:00.0,309220868096,30000000000
card1,0000:88:00.0,309220868096,808349696
"""
_ROCMINFO = """Agent 1
  Uuid:                    CPU-XX
  Device Type:             CPU
Agent 2
  Uuid:                    GPU-46c1d72dcdc11989
  Device Type:             GPU
  BDFID:                   34816
Agent 3
  Uuid:                    GPU-be8bd961d1e61412
  Device Type:             GPU
  BDFID:                   2048
"""


def test_amd_devices_get_the_rocr_uuid_of_their_pci_bus(monkeypatch):
    import _harness.denoise as denoise_mod

    monkeypatch.setattr(denoise_mod, "vendor", lambda: denoise_mod.AMD)
    monkeypatch.setattr(denoise_mod, "_rocm", lambda args: _ROCM_SMI_VRAM_BUS if "--showbus" in args else None)
    monkeypatch.setattr(denoise_mod, "_rocminfo", lambda: _ROCMINFO)
    monkeypatch.setattr(denoise_mod, "_amd_name", lambda index: "MI350X")

    card0, card1 = denoise_mod.list_devices()
    assert [(d.index, d.uuid) for d in (card0, card1)] == [(0, "GPU-be8bd961d1e61412"), (1, "GPU-46c1d72dcdc11989")]
    assert denoise_mod.select_device("auto").uuid == "GPU-46c1d72dcdc11989"


def test_amd_identity_and_least_used_selection_survive_missing_management_tools(tmp_path, monkeypatch):
    from _harness import denoise

    nodes, pci = tmp_path / "nodes", tmp_path / "pci"
    for ordinal, bus, unique_id, used in [(2, 0x88, 0x46c1d72dcdc11989, 808349696),
                                          (5, 0x08, 0xbe8bd961d1e61412, 30000000000)]:
        node = nodes / str(ordinal)
        node.mkdir(parents=True)
        props = {
            "simd_count": 1024, "vendor_id": 0x1002, "device_id": 0x75a0, "unique_id": unique_id, "location_id":
            bus << 8, "domain": 0
        }
        (node / "properties").write_text("".join(f"{k} {v}\n" for k, v in props.items()))
        device = pci / f"0000:{bus:02x}:00.0"
        device.mkdir(parents=True)
        (device / "mem_info_vram_used").write_text(str(used))
    monkeypatch.setattr(denoise, "_KFD_NODES", str(nodes), raising=False)
    monkeypatch.setattr(denoise, "_PCI_DEVICES", str(pci))
    monkeypatch.setattr(denoise, "_smi", lambda args: None)
    monkeypatch.setattr(denoise, "_rocm", lambda args: None)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", os.environ.get("ROCR_VISIBLE_DEVICES", ""))
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    selected = denoise.select_device()
    assert selected.uuid == "GPU-46c1d72dcdc11989"
    assert selected.pci_bus == "0000:88:00.0"
    assert selected.arch == "gfx950"
    assert selected.memory_used_mib == pytest.approx(808349696 / 1024 / 1024)
    assert selected.pin()
    assert os.environ["ROCR_VISIBLE_DEVICES"] == selected.uuid


class _FakeNvml:
    """NVML with one H100: what a container without nvidia-smi still has."""

    TEXT = {
        "nvmlDeviceGetName": "NVIDIA H100", "nvmlDeviceGetUUID": "GPU-nvml-0", "nvmlSystemGetDriverVersion": "580.1"
    }
    UINT = {
        "nvmlDeviceGetIndex": 0, "nvmlDeviceGetMaxClockInfo": 1980, "nvmlDeviceGetPowerUsage": 120000,
        "nvmlDeviceGetPowerManagementLimit": 650000, "nvmlDeviceGetTemperature": 40, "nvmlDeviceGetPersistenceMode": 1
    }

    def __init__(self):
        self.lib = self

    def count(self):
        return 1

    def by_index(self, index):
        return "h0" if index == 0 else None

    def handle(self, uuid):
        return "h0" if uuid == "GPU-nvml-0" else None

    def text(self, fn, *args):
        return self.TEXT.get(fn)

    def uint(self, fn, *args):
        return self.UINT.get(fn)

    def sample(self, handle):
        return 1755, 0x4

    def nvmlDeviceGetMemoryInfo(self, handle, mem):
        mem._obj.used = 518 * 2**20
        return 0

    def nvmlDeviceGetPciInfo_v3(self, handle, pci):
        pci._obj.bus_id = b"00000000:18:00.0"
        return 0

    def nvmlDeviceGetPowerManagementLimitConstraints(self, handle, lo, hi):
        hi._obj.value = 700000
        return 0


def test_nvidia_inventory_falls_back_to_nvml_without_nvidia_smi(monkeypatch, tmp_path):
    # MAST containers mount the driver's libnvidia-ml but not nvidia-smi.
    from _harness import denoise

    monkeypatch.setattr(denoise.shutil, "which", lambda name: None)
    monkeypatch.setattr(denoise, "_nvml", _FakeNvml())
    (tmp_path / "0000:18:00.0").mkdir()
    (tmp_path / "0000:18:00.0" / "numa_node").write_text("1\n")
    monkeypatch.setattr(denoise, "_PCI_DEVICES", str(tmp_path))
    monkeypatch.setattr(denoise, "numa_bound", lambda node: True)
    assert denoise.vendor() == denoise.NVIDIA
    (device, ) = denoise.list_devices()
    assert (device.index, device.name, device.uuid) == (0, "NVIDIA H100", "GPU-nvml-0")
    assert device.memory_used_mib == pytest.approx(518)
    assert denoise.select_device().uuid == "GPU-nvml-0"
    assert denoise.gpu_uuid(0) == "GPU-nvml-0"
    state = denoise.gpu_state("GPU-nvml-0")
    assert state.available and state.index == 0 and state.driver == "580.1"
    assert (state.sm_clock_mhz, state.max_sm_clock_mhz, state.event_reason_names) == (1755, 1980, ["sw_power_cap"])
    assert (state.power_draw_w, state.power_limit_w, state.max_power_limit_w) == (120, 650, 700)
    assert (state.temperature_c, state.persistence_mode) == (40, "Enabled")
    assert denoise.numa_node("GPU-nvml-0") == 1
    # Other processes on the GPU are visible only to nvidia-smi.
    assert denoise.check(0) == ["nvidia-smi unavailable: cannot verify tenancy"]


def test_required_benchmark_gpu_cannot_be_an_empty_success(monkeypatch):
    from _harness import denoise

    monkeypatch.setattr(denoise, "list_devices", lambda: [])
    with pytest.raises(RuntimeError, match="No benchmark GPU discovered"):
        denoise.select_device()


@pytest.mark.parametrize("mapped_index", [None, 6])
def test_fallback_inventory_governs_only_its_pci_matched_gpu(tmp_path, monkeypatch, mapped_index):
    from _harness import denoise

    calls = []
    bus = None if mapped_index is None else f"device,PCI Bus\ncard{mapped_index},0000:88:00.0"
    monkeypatch.setattr(denoise, "_PCI_DEVICES", str(tmp_path))
    monkeypatch.setattr(denoise, "_rocm", lambda args: bus)
    monkeypatch.setattr(denoise.Governor, "_sudo", lambda self, args: calls.append(args) or True)
    device = denoise.Device(denoise.AMD, 1, "MI350X", uuid="GPU-46c1d72dcdc11989", pci_bus="0000:88:00.0")
    with denoise.Governor(device) as governor:
        if mapped_index is None:
            assert "PCI sysfs path unavailable" in " ".join(governor.skipped)
    if mapped_index is None:
        assert calls == []
    else:
        assert [args[2] for args in calls] == [str(mapped_index)] * 4


def _make_amd_sysfs_device(root, pci_bus, *, power_cap_uw=750_000_000, power_cap_max_uw=1_000_000_000):
    pci = root / pci_bus
    hwmon = pci / "hwmon" / "hwmon14"
    hwmon.mkdir(parents=True)
    (pci / "power_dpm_force_performance_level").write_text("auto\n")
    (pci / "pp_od_clk_voltage").write_text("OD_SCLK:\n0: 500Mhz\n1: 2200Mhz\n")
    (hwmon / "power1_cap").write_text(f"{power_cap_uw}\n")
    (hwmon / "power1_cap_max").write_text(f"{power_cap_max_uw}\n")
    (hwmon / "power1_cap_min").write_text("0\n")
    (hwmon / "power1_cap_default").write_text(f"{power_cap_max_uw}\n")
    return pci


def test_amd_sysfs_governing_targets_only_pci_matched_device_and_restores(tmp_path, monkeypatch):
    import subprocess

    from _harness import denoise

    _make_amd_sysfs_device(tmp_path, "0000:08:00.0")
    selected_pci = _make_amd_sysfs_device(tmp_path, "0000:88:00.0", power_cap_uw=800_000_000,
                                          power_cap_max_uw=1_000_000_000)
    writes = []

    def fake_run(cmd, *, input=None, **kwargs):
        assert cmd[:3] == ["sudo", "-n", "tee"]
        writes.append((cmd[3], input))
        return subprocess.CompletedProcess(cmd, 0, stdout=input or "", stderr="")

    monkeypatch.setattr(denoise, "_PCI_DEVICES", str(tmp_path))
    monkeypatch.setattr(denoise, "_rocm", lambda args: None)
    monkeypatch.setattr(denoise.subprocess, "run", fake_run)

    # MI355X requests 1400 W, which must clamp to this board's 1000 W power1_cap_max.
    device = denoise.Device(denoise.AMD, 1, "MI355X", uuid="GPU-46c1d72dcdc11989", pci_bus="0000:88:00.0")
    with denoise.Governor(device) as governor:
        assert "perf determinism 2100 MHz" in governor.applied
        assert "power cap 1000 W" in governor.applied
        assert not any("perf determinism" in s or "power cap" in s for s in governor.skipped)

    level = str(selected_pci / "power_dpm_force_performance_level")
    od = str(selected_pci / "pp_od_clk_voltage")
    cap = str(selected_pci / "hwmon" / "hwmon14" / "power1_cap")
    assert all("0000:08:00.0" not in path for path, _ in writes)
    assert writes == [
        (level, "perf_determinism\n"),
        (od, "s 1 2100\n"),
        (od, "c\n"),
        (cap, "1000000000\n"),
        (cap, "800000000\n"),
        (level, "auto\n"),
    ]


def test_amd_sysfs_governing_reports_truthful_skips_when_unwritable(tmp_path, monkeypatch):
    import subprocess

    from _harness import denoise

    selected_pci = _make_amd_sysfs_device(tmp_path, "0000:88:00.0")
    device = denoise.Device(denoise.AMD, 1, "MI350X", uuid="GPU-46c1d72dcdc11989", pci_bus="0000:88:00.0")
    monkeypatch.setattr(denoise, "_PCI_DEVICES", str(tmp_path))
    monkeypatch.setattr(denoise, "_rocm", lambda args: None)

    ro_writes = []

    def fail_readonly(cmd, *, input=None, **kwargs):
        ro_writes.append((cmd[3], input))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"tee: {cmd[3]}: Read-only file system\n")

    monkeypatch.setattr(denoise.subprocess, "run", fail_readonly)
    with denoise.Governor(device) as governor:
        assert governor.applied == []
        assert "perf determinism (sysfs is read-only)" in governor.skipped
        assert "power cap (sysfs is read-only)" in governor.skipped
    # Exit must not issue restore writes for settings that were never applied.
    assert len(ro_writes) == 2

    partial_writes = []

    def fail_od_commit(cmd, *, input=None, **kwargs):
        partial_writes.append((cmd[3], input))
        if cmd[3].endswith("pp_od_clk_voltage"):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"tee: {cmd[3]}: Invalid argument\n")
        return subprocess.CompletedProcess(cmd, 0, stdout=input or "", stderr="")

    monkeypatch.setattr(denoise.subprocess, "run", fail_od_commit)
    with denoise.Governor(device) as governor:
        assert "perf determinism 2100 MHz" not in governor.applied
        assert any("perf determinism (sysfs write failed:" in s for s in governor.skipped)
        assert "power cap 1000 W" in governor.applied
    level = str(selected_pci / "power_dpm_force_performance_level")
    # Failed clock programming must immediately roll back perf_determinism to auto.
    assert (level, "perf_determinism\n") in partial_writes
    assert (level, "auto\n") in partial_writes


def test_sampler_join_does_not_shadow_thread_internals():
    from _harness.denoise import _Sampler

    sampler = _Sampler(uuid=None)
    sampler.start()
    trace = sampler.finish()  # raised TypeError before the rename
    assert trace.samples == 0  # no NVML handle, so nothing was collected
    assert not sampler.is_alive()


def test_arch_matches_the_part():
    from _harness.denoise import AMD, NVIDIA, Device

    assert Device(NVIDIA, 0, "NVIDIA B200").arch == "sm100"
    assert Device(NVIDIA, 0, "NVIDIA H100 80GB HBM3").arch == "sm90"
    assert Device(AMD, 0, "MI300X").arch == "gfx942"
    # "GB200" contains "B200"; both map to sm100, but the longer key must win so
    # the table stays correct if they ever diverge.
    assert Device(NVIDIA, 0, "NVIDIA GB200").arch == "sm100"
    assert Device(AMD, 0, "MI350X").arch == "gfx950"
    assert Device(AMD, 0, "MI355X").arch == "gfx950"
    assert Device(AMD, 0, "MI450X").arch == "gfx1250"
    assert Device(AMD, 0, "MI455X").arch == "gfx1250"


def test_amd_numa_node_resolves_through_pci_not_the_drm_index(tmp_path, monkeypatch):
    from _harness import denoise

    pci = tmp_path / "0000:c8:00.0"
    pci.mkdir()
    (pci / "numa_node").write_text("1\n")
    monkeypatch.setattr(denoise, "_PCI_DEVICES", str(tmp_path))
    # rocm-smi reports the domain in uppercase; sysfs spells it lowercase.
    monkeypatch.setattr(denoise, "_rocm", lambda args: "device,PCI Bus\ncard6,0000:C8:00.0")

    assert denoise._amd_numa_node(6) == 1
    # A device whose bus id is not in the listing gets None, not another's node.
    assert denoise._amd_numa_node(7) is None


def test_gpu_uuid_reads_the_physical_index_not_torchs(monkeypatch):
    from _harness import denoise

    # nvidia-smi numbers physical GPUs whatever the visibility variable says;
    # with GPU 4 pinned, torch knows it only as device 0.
    monkeypatch.setattr(denoise, "_smi", lambda args: "GPU-physical-4" if args[:2] == ["-i", "4"] else None)

    assert denoise.gpu_uuid(4) == "GPU-physical-4"
    assert denoise.gpu_uuid(5) is None


def test_auto_selection_picks_the_least_used_gpu(monkeypatch):
    import _harness.denoise as denoise_mod
    from _harness.denoise import NVIDIA, Device

    fleet = [
        Device(NVIDIA, 0, "NVIDIA B200", memory_used_mib=14178),
        Device(NVIDIA, 1, "NVIDIA B200", memory_used_mib=4),
        Device(NVIDIA, 2, "NVIDIA B200", memory_used_mib=1254),
    ]
    monkeypatch.setattr(denoise_mod, "list_devices", lambda: fleet)
    assert denoise_mod.select_device("auto").index == 1
    assert denoise_mod.select_device("2").index == 2
    with pytest.raises(ValueError):
        denoise_mod.select_device("9")


def test_governor_is_inert_without_a_device():
    from _harness.denoise import Governor

    with Governor(None) as g:
        pass
    assert g.applied == []
    assert g.skipped and "no GPU" in g.skipped[0]


def test_governor_can_be_disabled():
    from _harness.denoise import Governor, NVIDIA, Device

    with Governor(Device(NVIDIA, 0, "NVIDIA B200"), enable=False) as g:
        pass
    assert g.applied == []


# --------------------------------------------------------------------------
# direction: the one op-specific axis that is a Case field
# --------------------------------------------------------------------------


def test_forward_keys_are_unchanged_by_the_direction_field():
    # Schema 3 added `direction`. Every key an op with no backward has ever
    # written has to survive it, or old artifacts stop being diffable.
    case = Case(op="mm", arch="sm100", dtype="float16", shape=(1024, 2048, 512, True, False))
    assert case.direction == "fwd"
    assert case.key == "mm/sm100/float16/1024x2048x512xTruexFalse"


def test_forward_and_backward_do_not_collide_in_the_artifact():
    shape = (4, 32, 4096, 128, False)
    fwd = Case(op="flash_attn", arch="sm100", dtype="bfloat16", shape=shape)
    bwd = Case(op="flash_attn", arch="sm100", dtype="bfloat16", shape=shape, direction="bwd")
    assert fwd.key != bwd.key
    assert bwd.key.endswith("/bwd")
    assert json.loads(json.dumps(fwd.to_dict()))["direction"] == "fwd"


# --------------------------------------------------------------------------
# extra: op-specific derived metrics
# --------------------------------------------------------------------------


def test_extra_defaults_to_empty_and_round_trips():
    result = Result(case=_case(), status=Status.OK)
    assert result.extra == {}
    doc = json.loads(json.dumps(artifact([result], env={})))
    assert doc["results"][0]["extra"] == {}


def test_declared_extra_columns_are_rendered_and_undeclared_ones_are_not():
    from _harness import report

    result = Result(case=_case(), status=Status.OK, tlx=summarize([1.0]),
                    extra={"ref_backend": "cudnn", "tokens": 32768})
    without = report.table([result])
    assert "cudnn" not in without and "32768" not in without

    with_col = report.table([result], (("ref bknd", "ref_backend"), ))
    assert "ref bknd" in with_col and "cudnn" in with_col
    # Only what was declared: `tokens` stays in the artifact.
    assert "32768" not in with_col


def test_a_missing_extra_key_renders_as_absent_not_as_a_crash():
    from _harness import report

    result = Result(case=_case(), status=Status.OK, tlx=summarize([1.0]), extra={})
    # The data row, not the dashed separator: the cell itself must be a dash.
    row = report.table([result], (("Mtok/s", "mtokens_per_s"), )).splitlines()[2]
    # ... <extra cell>  <status>  <best config>
    assert row.split()[-3:] == ["-", "ok", "-"]


# --------------------------------------------------------------------------
# verdict: the absolute floor, for an op with no reference
# --------------------------------------------------------------------------


def test_floor_gates_an_op_that_has_no_reference():
    from _harness import verdict

    slow = verdict.judge(_case(), _stat(mean=40.0), None, floor_tflops=100.0)
    assert slow.status is Status.PIP
    assert "under the 100 TFLOP/s floor" in "; ".join(slow.notes)

    fast = verdict.judge(_case(), _stat(mean=140.0), None, floor_tflops=100.0)
    assert fast.status is Status.OK


def test_no_floor_means_a_reference_less_op_reports_rather_than_gates():
    from _harness import verdict

    assert verdict.judge(_case(), _stat(mean=1.0), None).status is Status.OK
    assert verdict.judge(_case(), _stat(mean=1.0), None, floor_tflops=None).status is Status.OK


def test_the_speedup_floor_wins_when_a_reference_exists():
    from _harness import verdict

    # A floor is the substitute for a ratio, not an addition to one: with a
    # reference present the ratio decides, so the two can never disagree.
    result = verdict.judge(_case(), _stat(mean=100.0), _stat(mean=50.0), floor_tflops=1e6)
    assert result.status is Status.OK


# --------------------------------------------------------------------------
# focus suites: composition and selection
# --------------------------------------------------------------------------


def test_focus_suites_are_hardware_agnostic_and_deduplicate_in_definition_order():
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry, FocusSuite

    common = FocusSuite("common", "mm", ((1, ), (2, )))
    workload = FocusSuite("workload", "mm", ((2, ), (3, )))
    defaults = {"gfx942": ("common", ), "gfx950": ("common", )}
    registry = FocusRegistry("mm", (common, workload), defaults)

    assert registry.shapes("gfx950") == ((1, ), (2, ))
    assert registry.shapes("gfx942") == ((1, ), (2, ))
    assert registry.selected_suite_names("gfx950") == ("common", )
    assert registry.shapes("gfx950", ("common", "workload")) == ((1, ), (2, ), (3, ))
    assert registry.shapes("gfx950", ("workload", )) == ((2, ), (3, ))
    assert registry.shapes("gfx942", ("workload", )) == ((2, ), (3, ))


def test_focus_suite_can_union_other_suites():
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry, FocusSuite

    first = FocusSuite("first", "mm", ((1, ), (2, )))
    second = FocusSuite("second", "mm", ((2, ), (3, )))
    combined = FocusSuite("all", "mm", includes=("first", "second"))
    registry = FocusRegistry("mm", (first, second, combined), {"gfx950": ("all", )})

    assert registry.resolved_shapes("all") == ((1, ), (2, ), (3, ))
    assert registry.all_shapes() == ((1, ), (2, ), (3, ))
    assert registry.shapes("gfx950") == ((1, ), (2, ), (3, ))
    assert registry.selected_suite_names("gfx950") == ("all", )


@pytest.mark.parametrize(
    "module_name",
    [
        "triton.tlx.ops.kernels.addmm._shapes",
        "triton.tlx.ops.kernels.collectives.all_reduce._shapes",
        "triton.tlx.ops.kernels.collectives.fused.all_reduce_norm_residual_norm._shapes",
        "triton.tlx.ops.kernels.collectives.fused.mm_all_reduce_norm_residual_norm._shapes",
        "triton.tlx.ops.kernels.fused.addmm_mul_add._shapes",
        "triton.tlx.ops.kernels.bmm._shapes",
        "triton.tlx.ops.kernels.flash_attn._shapes",
        "triton.tlx.ops.kernels.flash_attn_mxfp8._shapes",
        "triton.tlx.ops.kernels.flash_attn_varlen._shapes",
        "triton.tlx.ops.kernels.flash_attn_varlen._backward_shapes",
        "triton.tlx.ops.kernels.grouped_mm._shapes",
        "triton.tlx.ops.kernels.hstu_attn._shapes",
        "triton.tlx.ops.kernels.hstu_cross_attn._shapes",
        "triton.tlx.ops.kernels.kda._shapes",
        "triton.tlx.ops.kernels.kda._prefill_shapes",
        "triton.tlx.ops.kernels.kda._decode_shapes",
        "triton.tlx.ops.kernels.fused.grouped_mm_swiglu._shapes",
        "triton.tlx.ops.kernels.fused.linear_rowscale._shapes",
        "triton.tlx.ops.kernels.fused.moe_router_topk_align._shapes",
        "triton.tlx.ops.kernels.fused.moe_mxfp4_sort_quant._shapes",
        "triton.tlx.ops.kernels.fused.norm_residual_norm._shapes",
        "triton.tlx.ops.kernels.fused.rmsnorm_gate._shapes",
        "triton.tlx.ops.kernels.megakernel.muse_decode_layer._shapes",
        "triton.tlx.ops.kernels.mla_window_attn._shapes",
        "triton.tlx.ops.kernels.mm._shapes",
        "triton.tlx.ops.kernels.mm_fp8._shapes",
        "triton.tlx.ops.kernels.moe._routing_shapes",
        "triton.tlx.ops.kernels.moe_finalize._shapes",
        "triton.tlx.ops.kernels.moe_mxfp._shapes",
        "triton.tlx.ops.kernels.norm._shapes",
        "triton.tlx.ops.kernels.fused.qk_norm_rope_kv_cache._shapes",
        "triton.tlx.ops.kernels.fused.qk_norm_rope._shapes",
        "triton.tlx.ops.kernels.router_gemm._shapes",
        "triton.tlx.ops.kernels.swiglu_ffn._shapes",
        "triton.tlx.ops.kernels.window_attn_varlen._shapes",
    ],
)
def test_operator_shape_modules_expose_the_l1_union(module_name):
    import importlib

    shapes = importlib.import_module(module_name)
    expected = tuple(dict.fromkeys((*shapes.SYNTHETIC, *shapes.FOCUS.all_shapes())))
    assert shapes.CORRECTNESS_SHAPES == expected


def test_operator_focus_suite_names_and_host_defaults_are_stable():
    import importlib
    import re

    expected = {
        "triton.tlx.ops.kernels.addmm._shapes": {
            "sm90": ("sm90_all", ),
            "gfx942": ("gfx942_all", ),
            "gfx950": ("gfx950_all", ),
        },
        "triton.tlx.ops.kernels.collectives.all_reduce._shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.collectives.fused.all_reduce_norm_residual_norm._shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.collectives.fused.mm_all_reduce_norm_residual_norm._shapes":
        {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.fused.addmm_mul_add._shapes": {"sm90": ("sm90_1", )},
        "triton.tlx.ops.kernels.bmm._shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.flash_attn._shapes": {
            "gfx1250": ("sm90_1", "gfx950_all"),
            "sm90": ("sm90_1", ),
            "sm100": ("sm100_1", ),
            "gfx950": ("gfx950_all", ),
        },
        "triton.tlx.ops.kernels.flash_attn_mxfp8._shapes": {
            "sm100": ("sm100_1", ),
            "gfx950": ("gfx950_1", ),
            "gfx1250": ("gfx1250_1", ),
        },
        "triton.tlx.ops.kernels.flash_attn_varlen._shapes": {
            "gfx950": ("gfx950_1", ),
            "sm90": ("sm90_all", ),
            "sm100": ("sm100_1", ),
        },
        "triton.tlx.ops.kernels.flash_attn_varlen._backward_shapes": {"gfx950": ("gfx950_1", )},
        "triton.tlx.ops.kernels.grouped_mm._shapes": {"sm90": ("sm90_1", )},
        "triton.tlx.ops.kernels.hstu_attn._shapes": {
            "sm100": ("sm100_1", ),
            "gfx950": (),
        },
        "triton.tlx.ops.kernels.hstu_cross_attn._shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.kda._shapes": {"sm100": ("sm100_1", )},
        "triton.tlx.ops.kernels.kda._prefill_shapes": {"gfx950": ("gfx950_1", )},
        "triton.tlx.ops.kernels.kda._decode_shapes": {"gfx950": ("gfx950_1", )},
        "triton.tlx.ops.kernels.fused.grouped_mm_swiglu._shapes": {"sm90": ("sm90_1", )},
        "triton.tlx.ops.kernels.fused.linear_rowscale._shapes": {"sm90": ("sm90_1", )},
        "triton.tlx.ops.kernels.fused.norm_residual_norm._shapes": {
            "gfx950": ("gfx950_all", ),
            "sm100": ("sm100_all", ),
        },
        "triton.tlx.ops.kernels.fused.rmsnorm_gate._shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.megakernel.muse_decode_layer._shapes": {"sm100": ("sm100_all", )},
        "triton.tlx.ops.kernels.mla_window_attn._shapes": {"sm90": ("sm90_1", )},
        "triton.tlx.ops.kernels.norm._cat_shapes": {"sm90": ("sm90_1", )},
        "triton.tlx.ops.kernels.norm._shapes": {
            "sm100": ("sm100_1", ),
            "sm90": ("sm90_1", ),
            "gfx950": ("gfx950_all", ),
        },
        "triton.tlx.ops.kernels.mm._shapes": {
            "sm90": ("sm90_baseline", "sm90_1"),
            "sm100": ("sm100_1", ),
            "gfx950": ("gfx950_all", ),
            "gfx942": ("gfx942_all", ),
        },
        "triton.tlx.ops.kernels.mm_fp8._shapes": {"gfx950": ("gfx950_1", )},
        "triton.tlx.ops.kernels.fused.moe_router_topk_align._shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.fused.moe_mxfp4_sort_quant._shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.moe._routing_shapes": {"gfx950": ("gfx950_all", )},
        "triton.tlx.ops.kernels.moe_finalize._shapes": {"sm100": ("sm100_all", )},
        "triton.tlx.ops.kernels.moe_mxfp._shapes": {"gfx1250": ("gfx1250_all", )},
        "triton.tlx.ops.kernels.fused.qk_norm_rope_kv_cache._shapes": {
            "gfx950": ("gfx950_all", ),
            "sm100": ("sm100_all", ),
        },
        "triton.tlx.ops.kernels.fused.qk_norm_rope._shapes": {"sm100": ("sm100_all", )},
        "triton.tlx.ops.kernels.router_gemm._shapes": {
            "gfx950": ("gfx950_all", ),
            "sm100": ("sm100_all", ),
            "gfx1250": ("gfx1250_all", ),
        },
        "triton.tlx.ops.kernels.swiglu_ffn._shapes": {"sm90": ("sm90_1", )},
        "triton.tlx.ops.kernels.window_attn_varlen._shapes": {"sm90": ("sm90_1", )},
    }
    pattern = re.compile(r"^(?:sm|gfx)\d+_(?:[1-9]\d*|all)$")
    for module_name, defaults in expected.items():
        registry = importlib.import_module(module_name).FOCUS
        assert dict(registry.defaults) == defaults
        assert all(suite.name == "sm90_baseline" or (module_name == "triton.tlx.ops.kernels.mm._shapes"
                                                     and suite.name == "gfx950_addmm") or pattern.fullmatch(suite.name)
                   for suite in registry.suites)

    mm = importlib.import_module("triton.tlx.ops.kernels.mm._shapes").FOCUS
    assert mm.suite("gfx942_2").includes == ("gfx950_2", )
    assert mm.resolved_shapes("gfx942_2") == mm.resolved_shapes("gfx950_2")
    assert mm.suite("gfx942_all").includes == ("gfx942_1", "gfx942_2")
    assert mm.suite("gfx950_all").includes == ("gfx950_1", "gfx950_2", "gfx950_3", "gfx950_addmm", "gfx950_4",
                                               "gfx950_5")

    addmm = importlib.import_module("triton.tlx.ops.kernels.addmm._shapes").FOCUS
    assert addmm.suite("gfx942_all").includes == ("gfx942_1", "gfx942_2", "gfx942_3", "gfx942_4")
    assert addmm.suite("gfx950_all").includes == ("gfx950_1", "gfx950_2", "gfx950_3", "gfx950_4")

    bmm = importlib.import_module("triton.tlx.ops.kernels.bmm._shapes").FOCUS
    assert bmm.suite("gfx950_all").includes == ("gfx950_1", "gfx950_2", "gfx950_3")

    flash_attn = importlib.import_module("triton.tlx.ops.kernels.flash_attn._shapes").FOCUS
    assert flash_attn.suite("gfx950_all").includes == ("gfx950_1", "gfx950_2", "gfx950_4")

    flash_attn_varlen = importlib.import_module("triton.tlx.ops.kernels.flash_attn_varlen._shapes").FOCUS
    assert flash_attn_varlen.suite("sm90_all").includes == ("sm90_1", "sm90_2", "sm90_3")

    hstu_cross_attn = importlib.import_module("triton.tlx.ops.kernels.hstu_cross_attn._shapes").FOCUS
    assert hstu_cross_attn.suite("gfx950_all").includes == ("gfx950_1", "gfx950_2")


def test_flash_attn_mxfp8_gfx950_benchmark_supports_backward(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_flash_attn_mxfp8")

    def directions(arch):
        monkeypatch.setattr(bench.driver, "arch", lambda: arch)
        return {case.direction for case in bench.cases(synthetic=True)}

    assert directions("gfx950") == {"fwd", "bwd"}
    assert directions("sm100") == {"fwd", "bwd"}
    assert directions("gfx1250") == {"fwd"}


def test_flash_attn_gfx950_benchmark_times_backward_guards_backward_only(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_flash_attn")
    monkeypatch.setattr(bench.driver, "arch", lambda: "gfx950")
    directions = {}
    for case in bench.cases():
        directions.setdefault(case.shape, set()).add(case.direction)

    def shapes(suite):
        return {tuple(shape[:5]) for shape in bench.SHAPE_SUITES.resolved_shapes(suite)}

    assert shapes("gfx950_4") and all(directions[shape] == {"bwd"} for shape in shapes("gfx950_4"))
    assert all(directions[shape] == {"fwd", "bwd"} for shape in shapes("gfx950_1"))
    assert all(directions[shape] == {"fwd"} for shape in shapes("gfx950_2"))


def test_flash_attn_varlen_backward_benchmark_cases_are_backward_only(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_flash_attn_varlen_backward")
    monkeypatch.setattr(bench.driver, "arch", lambda: "gfx950")

    focus = bench.cases()
    assert len(focus) == len(bench.SHAPE_SUITES.resolved_shapes("gfx950_1")) == 3
    assert {case.direction for case in (*focus, *bench.cases(synthetic=True))} == {"bwd"}


def test_flash_attn_varlen_backward_workloads_reproduce_their_totals():
    from triton.tlx.ops.kernels.flash_attn_varlen._backward_shapes import CORRECTNESS_SHAPES, lengths

    for shape in CORRECTNESS_SHAPES:
        lens_q, lens_k = lengths(shape)  # raises when the rule misses the shape's totals or maxima
        if shape.causal:
            assert lens_q == lens_k, "causal attention needs identical Q and K/V offsets"


def test_hstu_cross_attn_reference_accepts_the_benchmark_inputs():
    import bench_hstu_cross_attn as bench

    inspect.signature(bench._reference()).bind(max_seq_len=128, alpha=1.0, q=None, k=None, v=None, seq_offsets=None,
                                               attn_scale=None, max_q_len=32, seq_offsets_q=None, num_softmax_heads=0,
                                               num_targets=None, shared_kv=True, enable_tma=False)


def test_hstu_cross_attn_benchmark_times_inference_shapes_forward_only(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_hstu_cross_attn")
    monkeypatch.setattr(bench.driver, "arch", lambda: "gfx950")
    inference = set(bench.SHAPE_SUITES.resolved_shapes("gfx950_1"))
    directions = {}
    for case in bench.cases():
        directions.setdefault(case.shape, set()).add(case.direction)

    assert {d for shape, ds in directions.items() if shape in inference for d in ds} == {"fwd"}
    assert all(ds == {"fwd", "bwd"} for shape, ds in directions.items() if shape not in inference)


def test_focus_suite_selection_rejects_unknown_names():
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry, FocusSuite

    baseline = FocusSuite("baseline", "mm", ((1, ), ))
    registry = FocusRegistry("mm", (baseline, ), {"sm100": ("baseline", )})
    with pytest.raises(ValueError, match="unknown focus suite.*missing.*baseline"):
        registry.shapes("sm100", ("missing", ))


def test_focus_suite_op_mismatch_is_rejected_explicitly():
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry, FocusSuite

    wrong_op = FocusSuite("baseline", "bmm", ((1, ), ))
    with pytest.raises(ValueError, match="baseline.*do not map to op 'mm'"):
        FocusRegistry("mm", (wrong_op, ), {"sm100": ("baseline", )})


# --------------------------------------------------------------------------
# driver: the adapter contract
# --------------------------------------------------------------------------

BENCH_MODULES = (
    "bench_addmm",
    "bench_addmm_mul_add",
    "bench_all_reduce",
    "bench_all_reduce_norm_residual_norm",
    "bench_flash_attn",
    "bench_flash_attn_mxfp8",
    "bench_flash_attn_varlen",
    "bench_flash_attn_varlen_backward",
    "bench_flash_attn_varlen_mxfp8",
    "bench_flash_attn_varlen_ragged",
    "bench_grouped_mm",
    "bench_grouped_mm_swiglu",
    "bench_hstu_attn",
    "bench_hstu_cross_attn",
    "bench_kda",
    "bench_kda_decode",
    "bench_kda_prefill",
    "bench_linear_rowscale",
    "bench_mla_window_attn",
    "bench_mm",
    "bench_mm_all_reduce_norm_residual_norm",
    "bench_mm_mxfp",
    "bench_mm_mxfp6",
    "bench_moe_router_topk_align",
    "bench_moe_mxfp4_sort_quant",
    "bench_moe_routing",
    "bench_moe_finalize",
    "bench_norm_residual_norm",
    "bench_norm",
    "bench_paged_decode",
    "bench_paged_prefill",
    "bench_qk_norm_rope_kv_cache",
    "bench_qk_norm_rope",
    "bench_router_gemm",
    "bench_rmsnorm_cat",
    "bench_rmsnorm_gate",
    "bench_swiglu_ffn",
    "bench_window_attn_varlen",
)


@pytest.mark.parametrize("module_name", BENCH_MODULES)
def test_every_bench_module_satisfies_the_adapter_contract(module_name):
    import importlib

    bench = importlib.import_module(module_name)
    for name in ("OP", "REF_NAME", "EXTRA_COLUMNS", "SHAPE_SUITES", "cases", "prepare", "supported", "default_json",
                 "run", "main"):
        assert hasattr(bench, name), f"{module_name} is missing {name}"
    assert all(len(col) == 2 for col in bench.EXTRA_COLUMNS)
    # An op with no reference must say so rather than leave it implicit.
    assert isinstance(bench.REF_NAME, str)


@pytest.mark.parametrize("module_name", BENCH_MODULES)
def test_synthetic_cases_are_well_formed_without_a_gpu(module_name):
    import importlib

    bench = importlib.import_module(module_name)
    cases = bench.cases(synthetic=True)
    assert cases, f"{module_name} has no synthetic shapes"
    for case in cases:
        assert case.op == bench.OP
        assert case.direction in ("fwd", "bwd")
        assert case.label, "an op must render its own shape tuple"
        assert case.key.count("/") >= 3


def test_mm_mxfp_benchmark_covers_both_public_scale_layouts(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_mm_mxfp")
    monkeypatch.setattr(bench.driver, "arch", lambda: "gfx950")
    cases = bench.cases(synthetic=True)
    assert {case.shape[-1] for case in cases} == {"natural", "cublas_blocked"}
    assert bench.REFERENCE_GATE is False
    assert len(cases) == 2 * len(bench.SYNTHETIC_SHAPES)
    assert all("'sf_layout':" in case.label for case in cases)


def test_mm_mxfp_benchmark_reports_logical_k_for_padded_shapes():
    from triton.tlx.ops.kernels.mm_mxfp._shapes import flops, label

    rendered = label(85, 3584, 25600, "natural")
    assert "'K': '25536'" in rendered
    assert "'K_kernel': '25600'" in rendered
    assert flops(85, 3584, 25600) == 2 * 85 * 3584 * 25536


def test_mm_mxfp_default_uses_preshuffled_contract_where_supported(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_mm_mxfp")
    monkeypatch.setattr(bench.driver, "arch", lambda: "gfx950")
    model_cases = [case for case in bench.cases() if case.shape[:3] in bench.MODEL_LINEAR_SHAPE_SET]
    assert len(model_cases) == 30
    assert sum(case.shape[-1] == "mfma_preshuffled" for case in model_cases) == 15
    assert sum(case.shape[-1] == "cublas_blocked" for case in model_cases) == 15
    assert len(bench.cases()) == 78


def test_mm_mxfp6_benchmark_mirrors_mm_mxfp_cases(monkeypatch):
    import importlib

    mxfp8 = importlib.import_module("bench_mm_mxfp")
    mxfp6 = importlib.import_module("bench_mm_mxfp6")
    monkeypatch.setattr(mxfp8.driver, "arch", lambda: "gfx950")
    # List equality, not sets: a reordering is drift too.
    assert [case.shape for case in mxfp6.cases()] == [case.shape for case in mxfp8.cases()]
    assert [case.shape for case in mxfp6.cases(synthetic=True)] == [case.shape for case in mxfp8.cases(synthetic=True)]
    assert "sm100" not in mxfp6.SHAPE_SUITES.defaults


def test_flash_attn_gfx950_has_runnable_focus_and_synthetic_shapes(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_flash_attn")
    monkeypatch.setattr(bench.driver, "arch", lambda: "gfx950")

    focus = bench.shapes()
    synthetic = bench.shapes(synthetic=True)
    assert focus
    assert synthetic
    assert all(shape.dtype == "bf16" for shape in (*focus, *synthetic))


def test_flash_attn_forward_only_shapes_have_no_backward_case(monkeypatch):
    import importlib

    bench = importlib.import_module("bench_flash_attn")
    monkeypatch.setattr(bench.driver, "arch", lambda: "gfx950")

    forward_only = {entry[:5] for entry in bench.FORWARD_ONLY}
    directions = {}
    for case in bench.cases():
        directions.setdefault(case.shape, set()).add(case.direction)
    selected = forward_only & directions.keys()
    assert selected
    assert all(directions[shape] == {"fwd"} for shape in selected)
    assert any(dirs == {"fwd", "bwd"} for dirs in directions.values())


def test_space_resolves_to_each_ops_own_default(monkeypatch):
    import importlib

    from _harness import driver

    monkeypatch.setattr(driver, "arch", lambda: "sm100")
    assert driver.resolve_space(importlib.import_module("bench_mm"), None) == "heuristic"
    assert driver.resolve_space(importlib.import_module("bench_flash_attn"), None) == "full"
    monkeypatch.setattr(driver, "arch", lambda: "gfx1250")
    assert driver.resolve_space(importlib.import_module("bench_flash_attn"), None) == "heuristic"
    assert driver.resolve_space(importlib.import_module("bench_flash_attn"), "full") == "full"
    assert driver.resolve_space(importlib.import_module("bench_mm"), "full") == "full"


@pytest.mark.parametrize("arch", ["gfx1250", "gfx950", "sm90", "sm100"])
@pytest.mark.parametrize("space", ["heuristic", "full"])
def test_attention_benchmark_follows_catalog_default(monkeypatch, arch, space):
    import dataclasses

    import bench_flash_attn as bench
    from triton.tlx.ops import _catalog

    key = (bench.OP, arch)
    monkeypatch.setitem(_catalog._BY_KEY, key, dataclasses.replace(_catalog.spec_for(*key), default_space=space))
    monkeypatch.setattr(bench.driver, "arch", lambda: arch)
    monkeypatch.setattr(_catalog, "_load", lambda impl: pytest.fail("reading a default must not import a kernel"))
    assert bench.driver.resolve_space(bench, None) == space
    assert bench.driver.resolve_space(bench, "full") == "full"


def test_attention_suite_listing_needs_no_supported_gpu(monkeypatch, capsys):
    import bench_flash_attn as bench

    monkeypatch.setattr(bench.driver, "arch", lambda: None)
    assert bench.main(["--list-suites"]) == 0
    assert "sm90_1" in capsys.readouterr().out


def test_bind_returns_the_four_entry_points_bound_to_the_module():
    import importlib

    from _harness import driver

    bench = importlib.import_module("bench_mm")
    supported, default_json, run, main = driver.bind(bench)
    assert callable(supported) and callable(run) and callable(main)
    assert default_json() == bench.default_json()
    assert default_json(("common", "large_m")).endswith(".common+large_m.json")


def test_suite_listing_shows_defaults():
    from _harness import driver
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry, FocusSuite

    common = FocusSuite("common", "mm", ((1, ), ))
    optional = FocusSuite("optional", "mm", ((2, ), ))
    combined = FocusSuite("all", "mm", includes=("common", "optional"))
    bench = type("Bench", (), {
        "SHAPE_SUITES":
        FocusRegistry("mm", (common, optional, combined), {
            "gfx950": ("all", ),
            "gfx942": ("common", ),
        })
    })

    assert driver.suite_listing(bench) == ("gfx950 default => all => common+optional\n"
                                           "gfx942 default => common")


def test_suite_listing_shows_an_explicit_empty_default():
    from _harness import driver
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry

    bench = type("Bench", (), {"SHAPE_SUITES": FocusRegistry("fake", (), {"gfx950": ()})})
    assert driver.suite_listing(bench) == "gfx950 default => (none)"


def test_suite_shape_listing_shows_typed_shapes():
    from _harness import driver
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry, FocusSuite

    suite = FocusSuite("baseline", "mm", ((1, 2), (3, 4)))
    bench = type("Bench", (), {"SHAPE_SUITES": FocusRegistry("mm", (suite, ), {"sm100": ("baseline", )})})

    assert driver.suite_shape_listing(bench, "baseline") == "baseline (2 shapes)\n(1, 2)\n(3, 4)"


# --------------------------------------------------------------------------
# driver: the best-config column
# --------------------------------------------------------------------------


def test_a_config_is_abbreviated_whichever_tile_spelling_a_kernel_uses():
    from _harness import driver

    config = triton.Config({"BLOCK_M": 128, "BLOCK_SIZE_N": 256, "SPLIT_K": 2}, num_warps=8, num_stages=3)
    assert driver._fmt_config(config) == "BM=128 BN=256 SPLIT_K=2 w8 s3"


def test_every_autotuned_kernel_a_case_launches_is_recorded(monkeypatch):
    """The column is the harness's, not an op's: whatever ran is what is named."""
    import types

    from triton.runtime.autotuner import Autotuner

    from _harness import driver

    stub = lambda self, *a, **k: None  # noqa: E731
    monkeypatch.setattr(Autotuner, "run", stub)

    def attn_fwd():
        pass

    def attn_bwd():
        pass

    captured: dict = {}
    with driver._record_configs(captured):
        for fn, warps in ((attn_fwd, 4), (attn_bwd, 8)):
            Autotuner.run(
                types.SimpleNamespace(base_fn=fn, best_config=triton.Config({"BLOCK_M": 64}, num_warps=warps,
                                                                            num_stages=2)))
    assert Autotuner.run is stub, "the patch must not outlive the launch"
    assert driver._render_configs(captured) == "attn_fwd: BM=64 w4 s2 | attn_bwd: BM=64 w8 s2"


def test_autotune_records_keep_the_tuning_origin_without_reusing_old_timings(monkeypatch):
    from triton import knobs
    from triton.runtime.autotuner import Autotuner
    from _harness import driver

    class Tuner:

        def kernel():
            pass

        base_fn = staticmethod(kernel)
        configs = [triton.Config({"BLOCK_M": 128}, num_ctas=2, maxnreg=96), triton.Config({"BLOCK_M": 64})]

        def __init__(self):
            self.cache = {(8, ): self.configs[1]}
            self.configs_timings = None

    previous_events = []

    def previous_listener(**event):
        previous_events.append(event)

    monkeypatch.setattr(knobs.autotuning, "listener", previous_listener)

    def launch(self, key, winner):
        self._last_key = (key, )
        if self._last_key not in self.cache:
            self.cache[self._last_key] = self.configs[winner]
            self.configs_timings = ({self.configs[0]: [0.03, 0.029, 0.031], self.configs[1]: float("inf")}
                                    if winner == 0 else {self.configs[0]: float("inf"), self.configs[1]: [0.029]})
            knobs.autotuning.listener(fn=self.base_fn, key=self._last_key, best_config=self.cache[self._last_key],
                                      configs_timings=self.configs_timings, cache_hit=False, duration=1.0)
        self.best_config = self.cache[self._last_key]

    monkeypatch.setattr(Autotuner, "run", launch)
    tuner = Tuner()
    records = {}
    with driver._record_configs({}, case_key="Z37", decisions=records):
        Autotuner.run(tuner, 64, 0)
    tuned = next(iter(records.values()))
    assert tuned["selection"] == "tuned" and tuned["selected_by_case"] == "Z37"
    assert tuned["config"]["num_ctas"] == 2 and tuned["config"]["maxnreg"] == 96
    assert tuned["candidates"][1]["timings_ms"] == [None]
    assert len(previous_events) == 1

    inherited = {}
    with driver._record_configs({}, case_key="Z40", decisions=inherited):
        Autotuner.run(tuner, 64, 1)
    cached = next(iter(inherited.values()))
    assert cached["key"] == ["64"] and cached["selection"] == "cached"
    assert cached["config"] == tuned["config"] and cached["selected_by_case"] == "Z37"
    assert cached["candidates"] == []
    assert len(previous_events) == 1

    tuner.cache.clear()
    retuned = {}
    with driver._record_configs({}, case_key="Z43", decisions=retuned):
        Autotuner.run(tuner, 64, 1)
    assert next(iter(retuned.values()))["selected_by_case"] == "Z43"
    assert Autotuner.run is launch and knobs.autotuning.listener is previous_listener
    result = Result(case=_case(), autotune=list(inherited.values()))
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["autotune"] == list(inherited.values())


@pytest.mark.parametrize("single_config", [False, True])
def test_unobserved_autotune_choices_do_not_invent_a_tuning_origin(monkeypatch, single_config):
    from triton.runtime.autotuner import Autotuner
    from _harness import driver

    class Tuner:

        def kernel():
            pass

        base_fn = staticmethod(kernel)
        configs = [triton.Config({"BLOCK_M": 64})] * (1 if single_config else 2)
        best_config = configs[0]
        cache = {(64, ): best_config}
        _last_key = (64, )
        configs_timings = {best_config: [99.0]}

    monkeypatch.setattr(Autotuner, "run", lambda self: None)
    records = {}
    with driver._record_configs({}, case_key="Z40", decisions=records):
        Autotuner.run(Tuner())
    row = next(iter(records.values()))
    assert row["selection"] == ("fixed" if single_config else "cached")
    assert row["selected_by_case"] is None and row["candidates"] == []
    assert row["key"] == (None if single_config else ["64"])


def test_autotune_observers_are_restored_when_warmup_raises(monkeypatch):
    from triton import knobs
    from triton.runtime.autotuner import Autotuner
    from _harness import driver

    previous = knobs.autotuning.listener

    def failed(self):
        raise RuntimeError("warmup failed")

    monkeypatch.setattr(Autotuner, "run", failed)
    with pytest.raises(RuntimeError, match="warmup failed"):
        with driver._record_configs({}, case_key="Z37", decisions={}):
            Autotuner.run(type("Tuner", (), {"cache": {}})())
    assert Autotuner.run is failed and knobs.autotuning.listener is previous


@pytest.mark.parametrize("recording_fails", [False, True])
def test_autotune_recording_preserves_measurement_and_best_config(monkeypatch, recording_fails):
    import types
    import torch
    from triton import knobs
    from triton.runtime.autotuner import Autotuner
    from _harness import driver

    class Tuner:

        def kernel():
            pass

        base_fn = staticmethod(kernel)

        def __init__(self, tile):
            self.cache = {}
            self.configs = [triton.Config({"BLOCK_M": tile})]
            self.best_config = self.configs[0]

    prepare_tuner, tlx_tuner, ref_tuner = (Tuner(tile) for tile in (32, 64, 128))

    def prepare_kernel():
        pass

    def tlx_kernel():
        pass

    def reference_kernel():
        pass

    prepare_tuner.base_fn, tlx_tuner.base_fn, ref_tuner.base_fn = prepare_kernel, tlx_kernel, reference_kernel

    def launch(self):
        return None

    monkeypatch.setattr(Autotuner, "run", launch)
    previous_listener = knobs.autotuning.listener
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(driver, "host_overhead_us", lambda fn: 0.0)
    measured = []

    def measure(fn, **kwargs):
        assert Autotuner.run is launch and knobs.autotuning.listener is previous_listener
        fn()
        measured.append(fn)
        return summarize([10.0])

    monkeypatch.setattr(driver, "measure", measure)
    if recording_fails:

        def fail(config):
            raise TypeError("unsupported recording value")

        monkeypatch.setattr(driver, "_config_spec", fail)

    def prepare(case, space):
        Autotuner.run(prepare_tuner)
        return driver.Prepared(tlx_fn=lambda: Autotuner.run(tlx_tuner), ref_fn=lambda: Autotuner.run(ref_tuner),
                               flop_count=1)

    result = driver.run_case(types.SimpleNamespace(prepare=prepare), _case(), space="full", cold=False)
    assert result.status == Status.OK and result.tlx.mean == 10.0 and len(measured) == 2
    assert result.best_config == driver._fmt_config(tlx_tuner.best_config)
    assert {row["phase"] for row in result.autotune} == {"prepare", "warmup", "reference"}
    if recording_fails:
        assert all(row.get("recording_error") == "TypeError" for row in result.autotune)
    else:
        assert all(row["selection"] == "fixed" for row in result.autotune)


def test_an_op_whose_kernels_are_not_autotuned_reports_no_config():
    from _harness import driver, report

    assert driver._render_configs({}) is None
    result = Result(case=_case(), status=Status.OK, tlx=summarize([1.0]))
    assert report.table([result]).splitlines()[2].endswith("-")


# --------------------------------------------------------------------------
# driver: how often the cold-compile pass is paid
# --------------------------------------------------------------------------


class _FakeBench:
    """A bench module stand-in whose `prepare` records what it was asked for."""

    OP = "fake"
    REF_NAME = ""
    EXTRA_COLUMNS = ()
    SHAPE_SUITES = None

    def __init__(self, cold_compile=None, directions=("fwd", "bwd"), n=3):
        if cold_compile is not None:
            self.COLD_COMPILE = cold_compile
        self._directions = directions
        self._n = n
        self.requested_suites = None

    def cases(self, synthetic=False, suites=None):
        self.requested_suites = suites
        return [
            Case(op=self.OP, arch="sm100", dtype="bfloat16", shape=(i, ), direction=d)
            for i in range(self._n)
            for d in self._directions
        ]


def _cold_flags(bench, monkeypatch, mode=None):
    """Which cases the driver would pay a cold pass for."""
    from _harness import driver

    seen = []

    def fake_run_case(_bench, case, *, space, cold=True, latency_mode="wallclock"):
        seen.append((case.direction, cold))
        return Result(case=case, status=Status.OK)

    monkeypatch.setattr(driver, "run_case", fake_run_case)
    monkeypatch.setattr(driver, "capture_env", lambda *a, **k: {})
    monkeypatch.setattr(driver, "stable", __import__("contextlib").contextmanager(lambda *a, **k: iter([{}])))
    driver.run(bench, space="full", cold_compile_mode=mode)
    return seen


def test_first_mode_samples_one_cold_pass_per_direction(monkeypatch):
    # The whole point: hstu_attn compiles 48 forward configs per cold pass, and
    # paying that once per case is most of the suite's runtime for a question
    # that is not per-shape.
    seen = _cold_flags(_FakeBench(cold_compile="first"), monkeypatch)
    assert [c for _, c in seen].count(True) == 2  # one fwd, one bwd
    assert {d for d, c in seen if c} == {"fwd", "bwd"}
    # And it is the FIRST of each, so a later shape never pays it.
    assert seen[0] == ("fwd", True) and seen[1] == ("bwd", True)
    assert all(not c for _, c in seen[2:])


def test_all_is_the_default_so_an_op_that_says_nothing_is_unchanged(monkeypatch):
    seen = _cold_flags(_FakeBench(), monkeypatch)
    assert all(cold for _, cold in seen)


def test_none_skips_every_cold_pass(monkeypatch):
    seen = _cold_flags(_FakeBench(cold_compile="none"), monkeypatch)
    assert not any(cold for _, cold in seen)


def test_prepared_graph_compile_time_reaches_verdict(monkeypatch):
    from types import SimpleNamespace
    import torch
    from _harness import driver

    compile_stat = CompileStat(t_cold_s=121.0, n_compiles=1, cap_s=120.0)
    bench = SimpleNamespace(prepare=lambda case, space: driver.Prepared(lambda: None, compile_stat=compile_stat))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(driver, "measure", lambda *a, **kw: summarize([1.0]))
    monkeypatch.setattr(driver, "host_overhead_us", lambda fn: 0.0)
    monkeypatch.setattr(driver, "cold_compile",
                        lambda *a, **kw: pytest.fail("must not time a graph replay as compilation"))
    result = driver.run_case(bench, _case(), space="heuristic", cold=False)
    assert result.t_cold_s == compile_stat.t_cold_s
    assert result.status == Status.PIP


def test_an_explicit_mode_overrides_the_ops_own(monkeypatch):
    seen = _cold_flags(_FakeBench(cold_compile="first"), monkeypatch, mode="all")
    assert all(cold for _, cold in seen)


def test_an_unknown_cold_compile_mode_is_rejected():
    from _harness import driver

    with pytest.raises(ValueError, match="cold_compile"):
        driver.resolve_cold_compile(_FakeBench(), "sometimes")


def test_focus_suite_selection_is_forwarded_and_recorded(monkeypatch):
    from triton.tlx.ops.kernels._shape_suites import FocusRegistry, FocusSuite

    bench = _FakeBench(cold_compile="none")
    common = FocusSuite("common", "fake", ((1, ), ))
    large_m = FocusSuite("large_m", "fake", ((2, ), ))
    bench.SHAPE_SUITES = FocusRegistry("fake", (common, large_m), {"sm100": ("common", )})
    _, env = _picked(monkeypatch, bench, suites=("common", "large_m"))
    assert bench.requested_suites == ("common", "large_m")
    assert env["shape_suites"] == ["common", "large_m"]


def test_synthetic_and_focus_suite_selection_are_mutually_exclusive(monkeypatch):
    from _harness import driver

    with pytest.raises(ValueError, match="--synthetic and --suite"):
        driver.run(_FakeBench(), space="full", synthetic=True, suites=("baseline", ))


def test_mm_still_times_every_case_and_the_full_space_ops_do_not():
    import importlib

    from _harness import driver

    # mm's cold pass is under a second at heuristic space, so sampling it would
    # drop information for no saving.
    assert driver.resolve_cold_compile(importlib.import_module("bench_mm"), None) == "all"
    for name in ("bench_flash_attn", "bench_hstu_attn", "bench_kda"):
        assert driver.resolve_cold_compile(importlib.import_module(name), None) == "first"


def test_a_case_with_no_cold_pass_reports_no_compile_time_and_is_not_gated():
    from _harness import report, verdict

    result = verdict.judge(_case(), _stat(mean=100.0), _stat(mean=100.0), compile_stat=None)
    assert result.t_cold_s is None
    assert result.status is Status.OK
    # input, ref, tlx, speedup, compile, ...
    assert report.table([result]).splitlines()[2].split()[4] == "-"


# --------------------------------------------------------------------------
# report: one table per direction
# --------------------------------------------------------------------------


def _result(direction="fwd", shape=(4, 32, 4096, 128, False)):
    case = Case(op="flash_attn", arch="sm100", dtype="bfloat16", shape=shape, direction=direction)
    return Result(case=case, status=Status.OK, tlx=summarize([1.0]), ref=summarize([1.0]), speedup=1.0)


def test_an_op_with_one_direction_gets_one_unlabelled_table():
    from _harness import report

    rendered = report.tables([_result(), _result(shape=(2, 32, 8192, 128, True))])
    assert "[fwd]" not in rendered
    assert len(rendered.splitlines()) == 4  # header, rule, two rows


def test_forward_and_backward_are_reported_as_two_tables():
    from _harness import report

    # Interleaved on the way in, as `cases()` produces them.
    rendered = report.tables([
        _result("fwd"),
        _result("bwd"),
        _result("fwd", (2, 32, 8192, 128, True)),
        _result("bwd", (2, 32, 8192, 128, True))
    ])
    assert "[fwd]" in rendered and "[bwd]" in rendered
    assert rendered.index("[fwd]") < rendered.index("[bwd]")
    # Each table has its own header, and each case landed under its own heading.
    fwd_block, bwd_block = rendered.split("[bwd]")
    assert fwd_block.count("ref TF/s") == 1 and bwd_block.count("ref TF/s") == 1
    assert fwd_block.count("4096") == 1 and bwd_block.count("4096") == 1


def test_the_summary_and_the_artifact_stay_whole_across_the_split(tmp_path):
    from _harness import report

    rendered = report.render([_result("fwd"), _result("bwd")], {}, tmp_path / "fa.json")
    assert rendered.count("2 ok") == 1  # one summary over both tables
    doc = json.loads((tmp_path / "fa.json").read_text())
    assert {r["case"]["direction"] for r in doc["results"]} == {"fwd", "bwd"}


def _picked(monkeypatch, bench, **kwargs):
    """The cases the driver would actually run."""
    from _harness import driver

    picked = []

    def fake_run_case(_bench, case, *, space, cold=True, latency_mode="wallclock"):
        picked.append(case)
        return Result(case=case, status=Status.OK)

    monkeypatch.setattr(driver, "run_case", fake_run_case)
    monkeypatch.setattr(driver, "capture_env", lambda *a, **k: {})
    monkeypatch.setattr(driver, "stable", __import__("contextlib").contextmanager(lambda *a, **k: iter([{}])))
    _, env = driver.run(bench, space="full", **kwargs)
    return picked, env


def test_head_counts_per_direction_not_overall(monkeypatch):
    # A flat slice of the interleaved fwd/bwd list would give `head/2` shapes of
    # each, so `--head 2` would quietly measure one shape.
    picked, _ = _picked(monkeypatch, _FakeBench(cold_compile="none", n=5), head=2)
    assert [(c.shape[0], c.direction) for c in picked] == [(0, "fwd"), (0, "bwd"), (1, "fwd"), (1, "bwd")]


def test_head_is_unchanged_for_an_op_with_one_direction(monkeypatch):
    picked, _ = _picked(monkeypatch, _FakeBench(cold_compile="none", directions=("fwd", ), n=5), head=2)
    assert [c.shape[0] for c in picked] == [0, 1]


def test_direction_filter_runs_before_head(monkeypatch):
    picked, env = _picked(monkeypatch, _FakeBench(cold_compile="none"), head=2, directions=("bwd", ))
    assert [c.direction for c in picked] == ["bwd", "bwd"]
    assert env["directions"] == ["bwd"]


# --------------------------------------------------------------------------
# driver: the selected device is the single source of truth
# --------------------------------------------------------------------------


@pytest.fixture
def unpinned_driver():
    """Restore the module-level device pin, which is process-wide."""
    from _harness import driver

    saved = list(driver._SELECTED)
    driver._SELECTED.clear()
    yield driver
    driver._SELECTED[:] = saved


def test_arch_follows_the_selected_device_not_physical_gpu_zero(unpinned_driver, monkeypatch):
    from _harness.denoise import NVIDIA, Device

    # A heterogeneous host: `--device 1` must not report GPU 0's arch, and
    # nvidia-smi enumerates physical devices whatever the visibility variable
    # says, so list_devices()[0] is simply the wrong answer here.
    monkeypatch.setattr(
        unpinned_driver, "list_devices",
        lambda: [Device(NVIDIA, 0, "NVIDIA H100"), Device(NVIDIA, 1, "NVIDIA B200")])
    # Unpinned falls back to the first device, i.e. what torch calls cuda:0 --
    # and GPU 0's sm90 is exactly what the old code would have reported for a
    # run pinned to the B200.
    assert unpinned_driver.arch() == "sm90"

    unpinned_driver.select(Device(NVIDIA, 1, "NVIDIA B200"))
    assert unpinned_driver.arch() == "sm100"
    assert unpinned_driver.device_index() == 1


def test_every_arch_consumer_reads_the_same_pin(unpinned_driver, monkeypatch):
    import importlib

    from _harness.denoise import NVIDIA, Device

    monkeypatch.setattr(unpinned_driver, "list_devices", lambda: [Device(NVIDIA, 0, "NVIDIA H100")])
    unpinned_driver.select(Device(NVIDIA, 3, "NVIDIA B200"))
    bench = importlib.import_module("bench_mm")
    # The artifact name, the support check and the cases all agree.
    assert unpinned_driver.default_json(bench).endswith("mm.sm100.json")
    assert unpinned_driver.supported(bench)
    assert {c.arch for c in bench.cases(synthetic=True)} == {"sm100"}


def test_no_gpu_stays_distinguishable_from_an_unset_pin(unpinned_driver, monkeypatch):
    monkeypatch.setattr(unpinned_driver, "list_devices", lambda: [])
    assert unpinned_driver.arch() is None
    assert unpinned_driver.device_index() == 0  # the denoise helpers still need an int


# --------------------------------------------------------------------------
# measure: the two latency modes
# --------------------------------------------------------------------------


def test_gpu_events_is_the_default_and_the_documented_vocabulary():
    from _harness import LATENCY_MODES
    from _harness.measure import measure

    assert LATENCY_MODES == ("wallclock", "gpu_events")
    assert "gpu_events" == inspect.signature(measure).parameters["mode"].default


def test_an_unknown_latency_mode_is_rejected():
    from _harness.measure import measure

    with pytest.raises(ValueError, match="mode must be one of"):
        measure(lambda: None, mode="profiler")


class _LaunchQueue:
    """A stream held by the gate, with a bounded launch queue.

    The gate holds the GPU until the host blocks on a full queue (or
    synchronizes). From then on a GPU-bound call keeps `capacity` operations
    queued, so the GPU stays that far behind the host; a host-bound call lets
    the GPU finish everything queued before each new operation arrives. A call
    that synchronizes drains the queue outright. `elapsed_time` returns the
    index of the gated run that recorded the event, so tests can tell which
    run a sample came from.
    """

    def __init__(self, capacity, host_bound):
        self.capacity, self.host_bound = capacity, host_bound
        self.queued = self.done = self.run = 0
        self.released = False
        self.gates = []

    def enqueue(self):
        self.queued += 1
        if not self.released and self.queued - 1 > self.capacity:
            self.released = True
        if self.released:
            behind = self.queued - 1 if self.host_bound else self.queued - self.capacity
            self.done = max(self.done, behind)

    def host_sync(self):
        self.released, self.done = True, self.queued

    def synchronize(self):
        self.queued = self.done = 0
        self.released = False


def _fake_launch_queue(monkeypatch, capacity=1024, host_bound=False):
    import types
    import torch
    import importlib

    timing = importlib.import_module("_harness.measure")
    q = _LaunchQueue(capacity, host_bound)
    elapsed = []

    class Event:

        def __init__(self, **kwargs):
            self.pos = None

        def record(self):
            q.enqueue()
            self.pos, self.run = q.queued, q.run

        def query(self):
            return q.released and q.done >= self.pos

        def elapsed_time(self, end):
            elapsed.append(self.run)
            return float(self.run)

    def sleep(cycles):
        q.run += 1
        q.gates.append(cycles)
        q.enqueue()

    active = types.SimpleNamespace(
        get_device_interface=lambda: types.SimpleNamespace(Event=Event, synchronize=q.synchronize),
        get_empty_cache_for_benchmark=lambda: "cache",
        clear_cache=lambda cache: q.enqueue(),
    )
    monkeypatch.setattr(triton.runtime.driver, "_active", active)
    monkeypatch.setattr(torch.cuda, "_sleep", sleep)
    return timing, q, elapsed


def test_gpu_events_times_a_gpu_bound_call_in_one_continuous_run(monkeypatch):
    # clear + start + kernel + end is four operations per call, so 500 calls
    # need 2000 against a 1024-deep queue (B200: 250 calls queue, 300 do not).
    # The host blocks once the queue fills, but the GPU never catches up with
    # it, so every sample is gap-free and the run is not split: the GPU sees
    # the same back-to-back load as earlier versions of the harness.
    timing, q, _ = _fake_launch_queue(monkeypatch)
    notes = []
    assert len(timing._gpu_event_samples(q.enqueue, 500, notes=notes)) == 500
    assert q.gates == [timing._GATE_CYCLES]
    assert notes == []


def test_gpu_events_retries_the_continuous_run_after_a_one_off_host_stall(monkeypatch):
    # A descheduled host thread lets the GPU drain the queue once. That says
    # nothing about the call, so it must not switch a GPU-bound case to
    # batches, which would change its load pattern and its numbers.
    timing, q, _ = _fake_launch_queue(monkeypatch)
    stalled = []

    def call():
        q.enqueue()
        if not stalled:
            stalled.append(True)
            q.host_sync()

    notes = []
    samples = timing._gpu_event_samples(call, 500, notes=notes)
    assert samples == [2.0] * 500  # all from the second continuous run
    assert q.gates == [timing._GATE_CYCLES, timing._GATE_CYCLES * timing._GATE_GROWTH]
    assert notes == []


def test_gpu_events_falls_back_to_batches_when_the_host_falls_behind(monkeypatch):
    timing, q, _ = _fake_launch_queue(monkeypatch, host_bound=True)
    notes = []
    samples = timing._gpu_event_samples(q.enqueue, 500, notes=notes)
    assert len(samples) == 500
    assert {1.0, 2.0}.isdisjoint(samples)  # nothing from the continuous runs that fell behind
    assert len(q.gates) == timing._CONTINUOUS_ATTEMPTS + 500 // timing._GATE_BATCH
    # Batches change the load pattern, so the result must say so.
    assert len(notes) == 1 and "batches" in notes[0]


def test_gpu_events_shrinks_batches_for_host_bound_multi_kernel_calls(monkeypatch):
    timing, q, _ = _fake_launch_queue(monkeypatch, host_bound=True)

    def backward():  # 20 launches per call, like an attention backward
        for _ in range(20):
            q.enqueue()

    assert len(timing._gpu_event_samples(backward, 500)) == 500
    g, grow = timing._GATE_CYCLES, timing._GATE_GROWTH
    # Two continuous runs, then batches of 100 and 50 overflow the queue; 25
    # fit. The gate grows with each failed batch and resets after a clean one.
    assert q.gates[:6] == [g, g * grow, g, g * grow, g * grow**2, g]


def test_gpu_events_certifies_no_samples_from_a_call_that_syncs_the_host(monkeypatch):
    timing, q, elapsed = _fake_launch_queue(monkeypatch)

    def syncs():  # e.g. a wrapper that calls .tolist() on a tensor the timed stream writes
        q.enqueue()
        q.host_sync()

    with pytest.raises(RuntimeError, match="could not certify"):
        timing._gpu_event_samples(syncs, 500)
    assert elapsed == []
    assert len(q.gates) == timing._CONTINUOUS_ATTEMPTS + timing._GATE_MAX_ATTEMPTS


def test_measure_passes_the_batch_fallback_note_to_its_caller(monkeypatch):
    timing, q, _ = _fake_launch_queue(monkeypatch, host_bound=True)
    notes = []
    timing.measure(q.enqueue, flop_count=1e9, mode="gpu_events", notes=notes)
    assert len(notes) == 1 and "batches" in notes[0]


def test_run_case_names_the_provider_that_fell_back_to_batches(monkeypatch):
    import types
    import torch
    from _harness import driver

    tlx_fn, ref_fn = lambda: None, lambda: None
    prep = driver.Prepared(tlx_fn=tlx_fn, ref_fn=ref_fn, flop_count=1_000_000, check=lambda: (True, ""))
    bench = types.SimpleNamespace(prepare=lambda *args: prep)

    def measure(fn, *, notes, **kwargs):
        if fn is tlx_fn:
            notes.append("timed in batches")
        return _stat(mean=2.0 if fn is tlx_fn else 1.0)

    monkeypatch.setattr(driver, "measure", measure)
    monkeypatch.setattr(driver, "host_overhead_us", lambda fn: 1.0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    result = driver.run_case(bench, _case(), space="full", cold=False)
    # After the verdict's notes, which lead the nightly failure summary.
    assert result.notes == ["speedup 2.000x", "tlx: timed in batches"]


@pytest.mark.parametrize("legacy_mode", ["gpu_events", "wallclock"])
@pytest.mark.parametrize("has_reference", [False, True])
def test_run_case_uses_only_gpu_timing_and_keeps_cpu_diagnostics(monkeypatch, legacy_mode, has_reference):
    import types
    import torch
    from _harness import driver, report

    tlx_fn, ref_fn = lambda: None, lambda: None
    prep = driver.Prepared(tlx_fn=tlx_fn, ref_fn=ref_fn if has_reference else None, flop_count=1_000_000, check=lambda:
                           (True, ""))
    bench = types.SimpleNamespace(prepare=lambda *args: prep)
    modes = []

    def measure(fn, *, mode, **kwargs):
        modes.append(mode)
        return _stat(mean=2.0 if fn is tlx_fn else 1.0)

    monkeypatch.setattr(driver, "measure", measure)
    monkeypatch.setattr(driver, "host_overhead_us", lambda fn: 80.0 if fn is tlx_fn else 16.0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    result = driver.run_case(bench, _case(), space="full", cold=False, latency_mode=legacy_mode)
    assert result.status is Status.OK
    assert result.tlx.mean == 2.0
    assert result.tlx_host_us == 80.0
    if has_reference:
        assert result.speedup == 2.0
        assert result.ref_host_us == 16.0
        assert modes == ["gpu_events", "gpu_events"]
    else:
        assert result.ref is result.ref_host_us is None
        assert modes == ["gpu_events"]
    doc = result.to_dict()
    assert "tlx_eager" not in doc and "ref_eager" not in doc
    rendered = report.table([result])
    assert "eager" not in rendered and "CPU us" in rendered
    assert "80.00" in rendered


def test_close_enough_allows_one_subnormal_step_on_near_zero_results():
    import torch
    from _harness import close_enough

    step = torch.finfo(torch.float16).eps * torch.finfo(torch.float16).tiny
    reference = torch.full((8, ), 2e-6, dtype=torch.float16)
    assert close_enough(reference + step, reference, 1e-3) == (True, "")
    assert not close_enough(reference + 4 * step, reference, 1e-3)[0]


@pytest.mark.parametrize("factor,expected", [(1.0, True), (2.0, False), (0.0, False), (float("nan"), False)])
def test_mxfp8_backward_check_validates_magnitude_and_finiteness(factor, expected):
    import torch
    from bench_flash_attn_mxfp8 import _backward_close_enough

    inputs = tuple(torch.ones(4, requires_grad=True) for _ in range(3))
    reference = sum(inputs)
    actual = inputs[0] * factor + inputs[1] + inputs[2]
    passed, message = _backward_close_enough(actual, reference, inputs, torch.ones_like(reference))
    assert passed is expected
    assert not message if passed else "dQ" in message


def test_mxfp8_backward_check_accepts_zero_gradients():
    import torch
    from bench_flash_attn_mxfp8 import _backward_close_enough

    inputs = tuple(torch.ones(4, requires_grad=True) for _ in range(3))
    actual = sum(inputs) * 0
    reference = sum(inputs) * 0
    assert _backward_close_enough(actual, reference, inputs, torch.ones_like(reference)) == (True, "")


def test_mxfp8_backward_check_rejects_nonfinite_reference():
    import torch
    from bench_flash_attn_mxfp8 import _backward_close_enough

    inputs = tuple(torch.ones(4, requires_grad=True) for _ in range(3))
    actual = sum(inputs)
    reference = inputs[0] * float("nan") + inputs[1] + inputs[2]
    passed, message = _backward_close_enough(actual, reference, inputs, torch.ones_like(reference))
    assert not passed
    assert "reference contains nonfinite" in message


def _run_with_failure(monkeypatch, gpu_usable_after):
    """Run five cases where the third raises; returns the results."""
    from _harness import driver

    def fake_run_case(_bench, case, *, space, cold=True, latency_mode="wallclock"):
        if case.shape == (2, ):
            raise RuntimeError("CUDA error: unspecified launch failure")
        return Result(case=case, status=Status.OK)

    monkeypatch.setattr(driver, "run_case", fake_run_case)
    monkeypatch.setattr(driver, "_gpu_usable", lambda: gpu_usable_after)
    monkeypatch.setattr(driver, "capture_env", lambda *a, **k: {})
    monkeypatch.setattr(driver, "stable", __import__("contextlib").contextmanager(lambda *a, **k: iter([{}])))
    results, _ = driver.run(_FakeBench(directions=("fwd", ), n=5), space="full")
    return results


def test_a_case_that_breaks_the_gpu_is_reported_once_and_ends_the_run(monkeypatch):
    # After a sticky device error every later case would fail with it; they are
    # not reported as failures of their own.
    results = _run_with_failure(monkeypatch, gpu_usable_after=False)
    assert [r.status for r in results] == [Status.OK, Status.OK, Status.ERROR]
    assert results[-1].notes[-1] == "2 later cases not run: this case broke the GPU context"

    # An ordinary error leaves the GPU usable, so the remaining cases still run.
    results = _run_with_failure(monkeypatch, gpu_usable_after=True)
    assert [r.status for r in results] == [Status.OK, Status.OK, Status.ERROR, Status.OK, Status.OK]


@pytest.mark.parametrize("uuid", ["GPU-0123456789abcdef", "GPU-XX"])
def test_amd_arch_uses_rocr_agent_without_product_name(monkeypatch, uuid):
    import _harness.denoise as denoise
    monkeypatch.setattr(denoise, "vendor", lambda: denoise.AMD)
    monkeypatch.setattr(denoise, "_rocm", lambda args: _ROCM_SMI_VRAM_BUS if "--showbus" in args else None)
    monkeypatch.setattr(denoise, "_amd_name", lambda index: "AMD Radeon Graphics")
    monkeypatch.setattr(denoise, "_amd_sysfs_devices", lambda: [])
    monkeypatch.setattr(
        denoise, "_rocminfo", lambda: f"""Agent 1
  Name: gfx1250
  Uuid: {uuid}
  Device Type: GPU
  BDFID: 34816
Agent 2
  Name: gfx950
  Uuid: GPU-abc123
  Device Type: GPU
  BDFID: 2048
""")
    card0, card1 = denoise.list_devices()
    assert (card0.arch, card1.arch) == ("gfx950", "gfx1250")
    assert card1.uuid == (None if uuid == "GPU-XX" else uuid)


def test_gfx1250_governor_does_not_guess_clock_or_power_policy(monkeypatch):
    from _harness.denoise import AMD, Device, Governor
    governor = Governor(Device(AMD, 0, "AMD Radeon Graphics", gpu_arch="gfx1250"))
    calls = []
    monkeypatch.setattr(governor, "_sudo", lambda args: calls.append(args))
    governor._govern_amd(governor.device)
    assert not calls
    assert governor.skipped


def test_gfx1250_attention_focus_cases_share_workload_suites(monkeypatch):
    from _harness import driver
    import bench_flash_attn as standalone
    import bench_torchtlx_flex_attention as flex
    from triton.tlx.ops.kernels.flash_attn._shapes import FOCUS

    monkeypatch.setattr(driver, "arch", lambda: "gfx1250")
    expected = {(s.batch, s.heads, s.context, s.head_dim)
                for s in FOCUS.shapes("gfx1250")
                if s.head_dim == 128 and not s.causal}
    for bench in (standalone, flex):
        cases = bench.cases()
        assert {case.shape[:4] for case in cases} == expected
        assert {case.dtype for case in cases} == {"float16", "bfloat16"}
        assert {case.direction for case in cases} == {"fwd"}


@pytest.mark.parametrize("arch", ["gfx1250", "gfx950", "sm100"])
def test_flex_first_use_cost_is_measured_on_every_arch(monkeypatch, tmp_path, arch):
    import contextlib
    import torch
    import bench_torchtlx_flex_attention as flex
    from _harness import driver

    tensor = torch.zeros((1, 2, 128, 128))
    measured = []

    def measure_first_use(fn):
        fn()
        measured.append(True)
        return CompileStat(t_cold_s=2.0)

    monkeypatch.setattr(driver, "arch", lambda: arch)
    monkeypatch.setattr(flex, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(flex, "flex_adapter", contextlib.nullcontext)
    monkeypatch.setattr(flex, "inputs", lambda *a, **kw: ((tensor, tensor, tensor), None, None))
    monkeypatch.setattr(flex, "compile_arm", lambda *a, **kw: (lambda: tensor, tensor))
    monkeypatch.setattr(flex, "cold_compile", measure_first_use)
    case = Case(flex.OP, arch, "float16", (1, 2, 128, 128, "noop"))
    prepared = flex.prepare(case, "heuristic")
    assert measured == [True]
    assert prepared.compile_stat.t_cold_s == 2.0
    assert prepared.extra["cold_start_scope"] == "inductor_graph_compile_and_capture"
