"""CI wheel compatibility checks without native builds or GPU execution."""
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]


class WheelBuildTest(unittest.TestCase):

    def setUp(self):
        self.job = yaml.load((ROOT / ".github/workflows/build.yml").read_text(),
                             Loader=yaml.BaseLoader)["jobs"]["build"]
        self.steps = self.job["steps"]

    def test_build_environment_has_a_fixed_compatibility_floor(self):
        self.assertEqual(self.job["runs-on"], "32-core-ubuntu")
        self.assertEqual(self.job.get("container"), "quay.io/pypa/manylinux_2_28_x86_64:latest")
        python = next(step for step in self.steps if step["name"] == "Set up Python")
        self.assertNotIn("uses", python)
        self.assertIn("/opt/python/cp312-cp312/bin", python["run"])
        environment = next(step for step in self.steps if step["name"] == "Set up build environment")
        self.assertIn('uv venv --python "${WHEEL_CACHE_PYTHON}"', environment["run"])
        self.assertNotIn("auditwheel", environment["run"])
        self.assertEqual(self.job["defaults"]["run"]["shell"], "bash")
        checkout = next(step for step in self.steps if step["name"] == "Checkout")
        git = next(step for step in self.steps if step["name"] == "Configure Git for the source checkout")
        self.assertIn('git config --global --add safe.directory "$GITHUB_WORKSPACE"', git["run"])
        cache = next(step for step in self.steps if step["name"] == "Reuse a wheel or acquire its build lease")
        self.assertLess(self.steps.index(checkout), self.steps.index(git))
        self.assertLess(self.steps.index(git), self.steps.index(cache))

    def test_native_caches_are_separate_from_host_builds(self):
        for name in ("Restore ccache", "Restore build dependencies"):
            cache = next(step for step in self.steps if step["name"] == name)
            self.assertIn("manylinux_2_28-", cache["with"]["key"])
            for prefix in cache["with"].get("restore-keys", "").splitlines():
                self.assertIn("manylinux_2_28-", prefix)

    def test_ci_runs_the_compatibility_checks_when_the_builder_changes(self):
        workflow = yaml.load((ROOT / ".github/workflows/ci-health.yml").read_text(), Loader=yaml.BaseLoader)
        paths = workflow["on"]["pull_request"]["paths"]
        self.assertIn(".github/workflows/build.yml", paths)
        self.assertIn(".github/scripts/test_wheel_build.py", paths)
        steps = workflow["jobs"]["test"]["steps"]
        self.assertTrue(any("test_wheel_build.py" in step.get("run", "") for step in steps))

    def test_only_abi_checked_wheels_reach_upload_and_cache(self):
        repair = next((step for step in self.steps if step["name"] == "Repair wheel for manylinux_2_28"), None)
        self.assertIsNotNone(repair)
        self.assertEqual(repair["if"], "steps.cache.outputs.hit != 'true'")
        self.assertIn("auditwheel repair --plat manylinux_2_28_x86_64", repair["run"])
        self.assertIn("-w dist/", repair["run"])
        build = next(step for step in self.steps if step["name"] == "Build wheel")
        self.assertIn("--out-dir raw-dist/", build["run"])
        self.assertIn("raw-dist/*.whl", repair["run"])
        self.assertLess(self.steps.index(build), self.steps.index(repair))
        for name in ("Validate wheel and prepare artifact", "Upload wheel to GitHub artifacts", "Upload wheel to S3",
                     "Publish validated wheel manifest or export wheel URL"):
            step = next(step for step in self.steps if step["name"] == name)
            self.assertLess(self.steps.index(repair), self.steps.index(step))
            self.assertNotIn("always()", step.get("if", ""))
        validation = next(step for step in self.steps if step["name"] == "Validate wheel and prepare artifact")
        self.assertIn("wheels=(dist/*.whl)", validation["run"])


if __name__ == "__main__":
    unittest.main()
