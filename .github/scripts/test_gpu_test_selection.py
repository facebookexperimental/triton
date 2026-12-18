import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gpu_test_selection


class GpuTestSelectionTest(unittest.TestCase):

    def select(self, skip, paths):
        with tempfile.TemporaryDirectory() as temp:
            event = Path(temp) / "event.json"
            event.write_text("{}")
            output = Path(temp) / "output"
            env = {
                "GITHUB_EVENT_NAME": "pull_request",
                "GITHUB_EVENT_PATH": str(event),
                "GITHUB_OUTPUT": str(output),
            }
            if skip is not None:
                env["GPU_CI_SKIP_PLATFORMS"] = skip
            with (
                    patch.dict(os.environ, env, clear=True),
                    patch.object(gpu_test_selection, "changed_paths", return_value=paths),
                    patch.object(gpu_test_selection.subprocess, "check_output", return_value="test-sha\n"),
            ):
                gpu_test_selection.main()
            return dict(line.split("=", 1) for line in output.read_text().splitlines())

    def test_skipped_platform_does_not_disable_other_platforms(self):
        selected = self.select(" B200, mi300 ", ["cmake/meta-llvm-info.json"])
        self.assertEqual(selected, dict(sha="test-sha", h100="true", b200="false", mi350="true", build="true"))

    def test_build_is_skipped_when_only_affected_platform_is_paused(self):
        selected = self.select(None, ["python/test/unit/tlx_ops/test_matmul_sm100.py"])
        self.assertEqual(selected, dict(sha="test-sha", h100="false", b200="false", mi350="false", build="false"))

    def test_b200_is_paused_without_repo_variable(self):
        for skip in (None, ""):
            with self.subTest(skip=skip):
                selected = self.select(skip, None)
                self.assertEqual(selected, dict(sha="test-sha", h100="true", b200="false", mi350="true", build="true"))

    def test_repo_variable_can_skip_other_platforms_while_b200_is_paused(self):
        selected = self.select(" MI350, mi300 ", None)
        self.assertEqual(selected, dict(sha="test-sha", h100="true", b200="false", mi350="false", build="true"))

    def test_unpausing_b200_restores_selection_unless_explicitly_skipped(self):
        with patch.object(gpu_test_selection, "PAUSED_PLATFORMS", ()):
            for skip, b200 in ((None, "true"), ("not-b200", "true"), ("b200", "false")):
                with self.subTest(skip=skip):
                    selected = self.select(skip, None)
                    self.assertEqual(selected, dict(sha="test-sha", h100="true", b200=b200, mi350="true", build="true"))
