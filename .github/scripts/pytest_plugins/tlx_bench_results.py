"""Route each operator's --json output to this job, including on older release branches."""
import os
from pathlib import Path


def pytest_runtest_setup(item):
    if item.name.startswith("test_op_perf["):
        item.config.option.json = str(
            Path(os.environ["TLX_BENCH_RESULTS"]) / f"{item.callspec.indices['module_name']}.json")
