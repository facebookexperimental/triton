import io
import json
from zipfile import ZipFile

import pytest

from nightly_ci_wheel import find_wheel

REPO = "facebookexperimental/triton"
BRANCH = "release/3.9.x"
SHA = "a" * 40
WHEEL = {
    "sha": SHA,
    "url":
    "https://gha-artifacts.s3.us-east-1.amazonaws.com/tritonci-artifacts/run_42_2/fbtriton-3.9.0+gitaaaaaaaa-cp312-cp312-linux_x86_64.whl",
    "filename": "fbtriton-3.9.0+gitaaaaaaaa-cp312-cp312-linux_x86_64.whl",
    "sha256": "b" * 64,
}


@pytest.mark.parametrize(("event", "missing_gpu", "skip_platforms", "wheel_attempt", "expected"), [
    ("workflow_dispatch", None, "", 2, WHEEL),
    ("pull_request", None, "", 2, None),
    ("push", "b200", "", 2, None),
    ("push", "b200", "b200", 2, WHEEL),
    ("push", "mi350", "b200", 2, None),
    ("push", None, "b200", 1, None),
])
def test_nightly_only_takes_wheels_from_the_passing_ci_attempt(event, missing_gpu, skip_platforms, wheel_attempt,
                                                               expected):
    run = {
        "id": 42,
        "run_attempt": 2,
        "event": event,
        "conclusion": "success",
        "head_repository": {"full_name": REPO},
        "head_branch": BRANCH,
        "head_sha": SHA,
    }

    def get(path):
        if "/workflows/gpu-tests.yml/runs?" in path:
            return {"workflow_runs": [run]}
        if "/runs/42/attempts/2/jobs?" in path:
            return {
                "jobs": [{"name": f"{gpu} / {gpu}-tlx-test", "conclusion": "success"}
                         for gpu in ("h100", "b200", "mi350")
                         if gpu != missing_gpu]
            }
        assert "/runs/42/artifacts?" in path
        return {"artifacts": [{"name": f"nightly-ci-wheel-{wheel_attempt}", "expired": False, "id": 7}]}

    def download(path):
        assert expected is not None and path.endswith("/artifacts/7/zip")
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("wheel.json", json.dumps({**WHEEL, "run_id": 42, "attempt": 2}))
        return stream.getvalue()

    assert find_wheel(REPO, BRANCH, SHA, get, download, skip_platforms=skip_platforms) == expected
