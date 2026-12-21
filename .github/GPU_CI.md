# GPU CI

`workflows/gpu-tests.yml` runs on pull requests, pushes to `main`, a six-hourly
schedule and manual dispatch. It selects platforms, calls `build.yml` once, then
passes the same wheel URL and SHA256 to `h100.yml`, `b200.yml`, `mi350.yml`, and `mi300.yml`.
Build and test checkouts use the same exact commit, including the merge commit
for PRs. The GPU workflows are reusable test workflows; trigger the parent to run
them. `fast-gpu-tests.yml` (Fast correctness) runs only on manual dispatch.
`workflows/gpu-tests-nightly.yml` runs suites too slow for PRs and pushes once a
day and on demand: it builds the same wheel and runs TritonBench on H100, B200
and MI350, filing nightly issues under the same platform workflow names. A
platform named in `GPU_CI_SKIP_PLATFORMS` is skipped, and its nightly issues are
left as they are.
Fork PRs have no AWS credentials. They reuse a ready S3 wheel through a read-only
lookup when one exists and otherwise build and pass the wheel through GitHub
artifacts; their downloads are checksum-verified too.

Push and PR platform selection uses the ordered rules in `gpu-test-paths.json`,
preserving the former individual workflow filters. PRs use a three-dot diff;
pushes compare the before/after SHAs. An unavailable diff runs all platforms.
Schedules run every six hours at minute zero. Manual runs accept a
comma-separated `platforms` list (`h100,b200,mi350,mi300`; Fast also accepts `cpu`);
blank keeps normal selection. A list restricts existing test work to those
platforms, and the run summary discloses the chosen list. Automatic runs ignore
this input.

Changes only to docs, Markdown outside `.github/`, LIT tests (`compiler.yml` runs
them) or agent instructions do not start the workflow: its `paths` trigger skips
them. Every path the trigger skips is one the selector skips on every platform.

To stop a platform, for example while its runners are offline, set the repository
variable `GPU_CI_SKIP_PLATFORMS` (for example `b200` or `b200,mi350,mi300`). The
platform's jobs then show as skipped, and new runs do not queue on its runners;
cancel runs already queued. Runs for pull requests from forks get no repository
variables, so the variable does not stop the platform there. To stop it in every
run, also add it to `PAUSED_PLATFORMS` in `scripts/gpu_test_selection.py`. B200
is paused both ways while its runner is offline (#5032).

Gluon's AMD coverage runs on MI300. While MI300 is skipped or paused (either
way above), the selector gives MI300's Gluon tests to MI350 instead
(`mi350-gluon-test`), and the run summary says so. When MI300 runs again, Gluon
leaves MI350 by itself.

Closing a PR cancels its GPU tests run.
`workflows/gpu-tests-cancel-on-close.yml` runs when a PR closes and joins the
PR's concurrency group (`gpu-tests-<number>`), which cancels that run. Main's
push runs test a landed change again, and a dropped change needs no result. The
workflow uses `pull_request`, because GitHub blocks `pull_request_target` in
public repositories by default. GitHub does not start `pull_request` workflows
for a PR with merge conflicts, so closing such a PR does not cancel its run.

## Checks and nightly reporting

Use **GPU tests** as the aggregate required check: it fails when any job in the
run failed or was cancelled. Skipped jobs (unselected or turned-off platforms) do
not fail it. On pull requests each test step stops at its first failure, so a red
PR reports sooner and shows only its first failures; pushes, schedules and manual
runs run every selected test, which issue filing needs. Reusable workflows
prefix individual check names, for example `h100 / h100-tlx-test`; branch rules
that require the old bare job names need to use the new names or the aggregate.
The nightly publisher accepts both old and new TLX check names during migration.

Nightly issue titles retain the previous platform workflow names. Last-green
lookup checks the relevant GPU job independently of sibling failures and includes
the old workflow's history. Compiler nightly reporting is unchanged.

## Wheel reuse

`build.yml` uses manylinux_2_28 x86-64 userspace and its CPython 3.12 interpreter. Cached and prebuilt native inputs must also meet that ABI. Auditwheel checks and tags the resulting wheel for manylinux_2_28 before the import check, artifact upload or ready-wheel publication. The build-recipe hash changes the ready-wheel identity, and the native dependency caches use separate manylinux keys. Rolling Nightly repacks this checked wheel without rebuilding native code.

`scripts/wheel_cache.py` stores a manifest under
`s3://gha-artifacts/tritonci-artifacts/wheel-cache/v1/`, keyed by repository,
resolved SHA, Python ABI, runner platform, and build recipe. A ready manifest
records the uploaded wheel's key, size, checksum, and expiry. Cache hits verify
that the object exists with the expected size; every GPU job verifies the
downloaded checksum before installing. Missing or expired artifacts rebuild.
Wheels retain the existing 14-day retention; reuse stops four hours before
expiry to allow downstream jobs time to download them.

Benchmark callers retain the repository, build ID, and resolved-commit interface.
Callers setting `skip_cache_save` bypass the wheel cache as well as GitHub cache
writes, and upload their wheel directly. Build IDs keep side A/B uploads distinct.

Fork PRs cannot take a lease. `wheel_cache.py lookup` reads the same manifest
without signing, reuses it only if it is ready for the exact identity, and treats
a missing, denied, expired, or malformed manifest as a miss that builds locally.
The bucket must allow anonymous reads of the cache prefix for forks to hit.

`build.yml`'s `wheel` output describes the validated wheel: its full identity,
URL, filename, SHA256, and the GitHub artifact it was uploaded to in this run.

Conditional S3 PUTs (`If-None-Match` / `If-Match`) provide one producer per cache
key. Waiters poll every 30 seconds for up to 90 minutes. The producer publishes
the ready manifest only after wheel validation and upload. An `always()` cleanup
releases failed builds; a lost runner's lease expires after four hours. Lease
duration must remain longer than the build job's entire timeout. An old producer
cannot publish over or release a replacement producer's lease.

The existing `gha_workflow_triton_artifacts` role needs `s3:GetObject` and
`s3:PutObject` on the cache prefix as well as the existing artifact permissions.
It also needs `s3:ListBucket` for missing keys to return 404 instead of 403. No
delete permission is needed for the cache. Authorization or service errors fail
the build rather than silently bypassing the producer lock.

## Codegen trace follow-up

On a PR whose build succeeded, the final **GPU tests** job publishes
`fast-followup-v1-attempt-<attempt>`, a manifest naming its run, attempt, PR, PR
head, test merge commit and wheel. The TLX codegen trace
(`tlx-codegen-trace.yml`) starts from that run's success (`workflow_run`), so a
PR whose GPU tests fail gets no trace.

The trace runs on the default branch, so `_fast-followup.yml` verifies the
producer from data instead of trusting it. The run, attempt and PR head come
from the event and are rechecked against the run's current API record (a later
re-run attempt makes the event `stale`). The PR, open or already closed for
landing, must still be the run's branch with the same head and with GitHub's
current test merge commit equal to the manifest's (a moved head or a newer base
is `stale`). The merge commit's parents come from git, and the wheel's identity
is recomputed with the build recipe at that merge commit. Artifacts are fetched
by exact name from exactly that run, and only their one expected file is
extracted. A fork's artifact wheel is copied into the trace run after its
checksum is checked. A run without a manifest (status `none`: it built no wheel)
and a stale one trace nothing; a failed verification fails the run.

The trace never builds PR code; without the head wheel it reports no signal. Its
base is a commit of the base branch: a cached wheel is looked up in the resolve
job, and only a miss starts a build, without credentials or cache writes
(`read_only_cache`) for a fork's PR. Jobs that check out PR code or install its
wheel hold read-only tokens with no persisted credentials and no OIDC; the PR
comment is a separate job that runs no PR code. A fork's PR gets the trace
summary and verdict artifact but no comment. The trigger works only once the
workflow is on the default branch.

## CI health dashboard

`/ci/` on the Pages site shows one tracked branch at a time (`main` or
`release/3.8.x`, chosen above the tabs; `TRACKED_BRANCHES` in
`scripts/ci_health_rules.py`). A PR run counts for its base branch and a Meta
LLVM bump branch's runs for its target. Four tabs, one owner each:

- **GPU tests** (on-call, commit author): has a push to the branch broken
  something new?
  A failing test is *new* if it passed on the previous push that ran its test
  step on the same GPU, and *known* if it failed there too. A known failure
  keeps the push it first failed at. A step that was skipped or hit a setup
  failure has no result and does not count.
- **Nightly & perf** (release and perf owners): the `nightly-fbtriton.yml`
  release, the latest `gpu-tests-nightly.yml` run per GPU (TritonBench), and
  the perf events from `/bench/`.
- **Pull requests** (PR author): the latest run of each PR, tagged *fails on
  <branch>* or *setup: CI* when the failure is not the author's.
- **Operations** (CI maintainers): GPU hours, job durations, setup failures,
  and what the `select` job ran per trigger, with runs where it failed, fell
  back to every suite, or skipped a GPU on a scheduled or manual run.

`ci-health.yml` runs `scripts/ci_health.py collect` every hour. It stores
`gpu-tests.yml`, `gpu-tests-nightly.yml` and `nightly-fbtriton.yml` runs, with
jobs and steps, on the `ci-health` release. For each failed GPU job it reads
the failing tests from the job log, and from each `select` job log it reads the
selection (`scripts/ci_health_logs.py`). `pages.yml` then runs
`ci_health.py render`, which computes `data.json` with
`scripts/ci_health_rules.py`. The page is `scripts/ci_health_dashboard.html`.

The dashboard depends on these properties of the GPU workflows:

- GPU job check names keep the `h100 / `, `b200 / `, `mi350 / ` or `mi300 / ` prefix. The
  prefix is how a job maps to a GPU.
- Every test step's name matches a pattern in `GROUPS` in `ci_health_rules.py`.
  Any other step counts as setup.
  `test_every_test_step_in_the_gpu_workflows_maps_to_a_group` fails when a
  `Run ...` step has no group.
- pytest prints its short test summary (`FAILED <nodeid> - <message>`). Flags
  that hide it, such as `-rN`, make every failure look like a crash of the whole
  step. Parametrized variants count as one test.
- Setup steps (install, download, checkout) match `INFRA_STEP`, so their
  failures are counted as CI's and not as test failures.
- The shared jobs keep the names `select` and `build` (its checks show as
  `build / build`). Main shows their failure as a build failure.
- `gpu_test_selection.py` keeps printing `GPU selection for <sha>: {...}`, and
  `Cannot determine changed paths` when it falls back to every suite.

To re-collect after a fix to the collector, run **CI Health** manually with
`since` set to an ISO time. GitHub keeps job logs for 90 days, so failures older
than that cannot be recovered.

## Local validation

```bash
python3 -m pytest .github/scripts/test_gpu_ci.py .github/scripts/test_nightly_select.py -s --tb=short
(cd .github/scripts && python3 -m pytest -q test_ci_health.py test_ci_health_rules.py test_ci_health_logs.py)
node --test .github/scripts/test_last_green_nightly.js
```

The Python tests need pytest, PyYAML, and boto3. They exercise conditional-write
races, failure recovery, expiry, path selection, and workflow dependencies
without contacting AWS or using a GPU. Hosted CI must validate the actual role's
S3 access and installation of the shared wheel on each GPU runner.
