"""Pure helpers for Meta LLVM bundle bumps: release lookup, manifest rendering and PR/issue text.

The Meta LLVM fork publishes immutable releases named llvm-<sha8>-<build> whose
assets are llvm-<sha8>-<suffix>-<build>.tar.gz plus a .sha256 file each. A
target branch tracks one fork branch; its pin moves to the release built from
that branch's tip once every required platform is published.
"""
from __future__ import annotations

import re
import textwrap

_TAG = re.compile(r"^llvm-([0-9a-f]{8})-([0-9]+)$")


def same_tree_chain(commits):
    """Leading commits that share the tip's tree, i.e. the tip plus any empty sync commits under it.

    commits: [(sha, tree), ...] newest first along first parents.
    """
    if not commits:
        return []
    tip_tree = commits[0][1]
    chain = []
    for sha, tree in commits:
        if tree != tip_tree:
            break
        chain.append(sha)
    return chain


def release_for(chain, releases):
    """Newest build of a release whose commit is in chain, or None.

    releases: GitHub release objects (tag_name, target_commitish, assets).
    """
    best = None
    for sha in chain:
        for release in releases:
            match = _TAG.match(release.get("tag_name", ""))
            if not match or release.get("target_commitish") != sha or not sha.startswith(match.group(1)):
                continue
            if best is None or int(match.group(2)) > best[1]:
                best = (release, int(match.group(2)))
        if best:
            return best[0]
    return None


def variants(release):
    """{suffix: (tarball_asset, sha256_asset)} for every platform with both files."""
    match = _TAG.match(release["tag_name"])
    short, build = match.group(1), match.group(2)
    names = {asset["name"]: asset for asset in release.get("assets", [])}
    found = {}
    pattern = re.compile(rf"^llvm-{short}-(.+)-{build}\.tar\.gz$")
    for name, asset in names.items():
        suffix = pattern.match(name)
        if suffix and f"{name}.sha256" in names:
            found[suffix.group(1)] = (asset, names[f"{name}.sha256"])
    return found


def parse_sha256_file(text, tarball_name):
    """Digest from a sha256sum-format line naming tarball_name."""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == tarball_name and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            return parts[0]
    raise ValueError(f"no sha256 for {tarball_name}")


def render(meta, release, sha256sums, repository):
    """New meta-llvm-info.json content for release, keeping existing key order and unrelated keys."""
    match = _TAG.match(release["tag_name"])
    updated = dict(meta)
    updated["llvm_hash"] = release["target_commitish"]
    updated["build_number"] = int(match.group(2))
    updated["release_base_url"] = f"https://github.com/{repository}/releases/download/{release['tag_name']}"
    updated["sha256sum"] = dict(sorted(sha256sums.items()))
    return updated


def _bump_text(repo, target, fork, fork_branch, meta, new, release=None):
    """(problem, solution, test plan, log header) prose shared by the commit message and the PR body."""
    old_tag = meta["release_base_url"].rsplit("/", 1)[-1]
    tip = new["llvm_hash"]
    tag = new["release_base_url"].rsplit("/", 1)[-1]
    published = f" (published {_date(release)})" if release else ""
    return (f"{repo}@{target} tracks the Meta LLVM fork branch {fork}@{fork_branch}. It pins {old_tag}, but the "
            "fork branch has a newer published release.",
            f"This points cmake/meta-llvm-info.json at {tag}{published}, built from fork tip {tip[:12]}.",
            "The pinned digests match the release's .sha256 assets and GitHub's asset digests "
            f"({', '.join(sorted(new['sha256sum']))}).",
            f"Fork changes in this bump ({meta['llvm_hash'][:12]}...{tip[:12]}):")


def commit_message(title, repo, target, fork, fork_branch, meta, new, log, width=72):
    """Commit message: bare Summary:/Test Plan: labels, wrapped at width for git log."""
    problem, solution, test, log_header = _bump_text(repo, target, fork, fork_branch, meta, new)

    def para(text):
        return textwrap.fill(text, width)

    def entry(sha, subject):
        line = f"  {sha[:12]} {subject}"
        return line if len(line) <= width else line[:width - 3] + "..."

    lines = [
        title, "", "Summary:", "**Problem**", "",
        para(problem), "", "**Solution**", "",
        para(solution), "", "Test Plan:",
        para(test), "", log_header
    ]
    lines += [entry(sha, subject) for sha, subject in log] or ["  (none)"]
    return "\n".join(lines)


def _fork_change(fork, sha, subject):
    """Markdown bullet for one fork commit: its commit link, then its fork PR link when the subject ends in a squash
    "(#N)"."""
    line = f"- [`{sha[:12]}`](https://github.com/{fork}/commit/{sha})"
    match = re.search(r"\s*\(#(\d+)\)\s*$", subject)
    if match:
        line += f" [#{match.group(1)}](https://github.com/{fork}/pull/{match.group(1)})"
        subject = subject[:match.start()]
    return f"{line} {subject}"


def compare_url(fork, old, new):
    return f"https://github.com/{fork}/compare/{old}...{new}"


def _adds(log, compare):
    """Count sentence for the fork changes, linking the fork's compare view."""
    return f"It adds [{len(log)} fork change{'s' if len(log) != 1 else ''}]({compare}){':' if log else '.'}"


def _fork_changes(fork, log, compare):
    """The count sentence, then one linked bullet per fork commit."""
    return [_adds(log, compare), *([""] if log else []), *[_fork_change(fork, sha, subject) for sha, subject in log]]


def _job_block(jobs):
    width = max((len(name) for name, _ in jobs), default=0)
    return ["```", *[f"{name:<{width}}  {conclusion}" for name, conclusion in jobs], "```"]


def pr_body(repo, target, fork, fork_branch, meta, new, log, release, sha, latest, jobs):
    """PR description: markdown headings, unwrapped paragraphs (GitHub turns each newline into a break), the fork
    changes as linked bullets under Solution, and the bump commit's GPU result in the Test Plan.

    sha: the bump commit; latest: {workflow file: run} that passed on it; jobs: [(name, conclusion)] that ran.
    """
    problem, solution, test, _ = _bump_text(repo, target, fork, fork_branch, meta, new, release)
    return "\n".join([
        "# Summary:", "", "**Problem**", "", problem, "", "**Solution**", "",
        f"{solution} {_adds(log, compare_url(fork, meta['llvm_hash'], new['llvm_hash']))}", *([""] if log else []),
        *[_fork_change(fork, c, subject) for c, subject in log], "", "# Test Plan:", "",
        f"GPU tests passed on the bump commit `{sha[:12]}`: {_runs_line(latest)}.", "", *_job_block(jobs), "", test
    ])


def issue_marker(target):
    """Hidden tag that identifies a target's tracking issue."""
    return f"<!-- meta-llvm-bump {target} -->"


def pick_tracking(issues, target):
    """(newest open tracking issue for target or None, older duplicates newest first).

    issues: [{"number": int, "body": str, ...}, ...] open issues in any order.
    """
    matches = sorted((i for i in issues if issue_marker(target) in (i.get("body") or "")), key=lambda i: i["number"],
                     reverse=True)
    return (matches[0] if matches else None), matches[1:]


def issue_release(body):
    """Release tag a tracking issue proposes, read from its Release: line, or None."""
    match = re.search(r"^Release: `(llvm-[0-9a-f]{8}-[0-9]+)`", body or "", re.MULTILINE)
    return match.group(1) if match else None


BAD_CONCLUSIONS = ("failure", "timed_out", "cancelled", "startup_failure")


def bot_branch_for(target):
    """Branch the bot pushes a target's bump to. scratch/** is excluded from the "Meta CLA Enforcement"
    ruleset, whose required "Meta CLA Check" cannot exist on a commit before its first push."""
    return "scratch/meta-llvm-bump/" + target.replace("/", "-")


def result_marker(kind, sha):
    """Hidden tag recording which commit an issue reports on and how: ready, failed or timeout."""
    return f"<!-- meta-llvm-bump-result {kind} {sha} -->"


def issue_result(body):
    """(kind, sha) from an issue's result marker, or (None, None)."""
    match = re.search(r"<!-- meta-llvm-bump-result (ready|failed|timeout) ([0-9a-f]{40}) -->", body or "")
    return (match.group(1), match.group(2)) if match else (None, None)


def verify_state(runs, workflows, age_hours, timeout_hours):
    """("running"|"timeout"|"done", {workflow file: latest run}) for one commit's push-triggered runs.

    runs: GitHub workflow run objects for the commit; workflows: the files that must run on it. A file with
    no run yet counts as running, so a missing push trigger surfaces as a timeout instead of a silent pass.
    """
    latest = {}
    for run in runs:
        name = run["path"].split("@")[0].rsplit("/", 1)[-1]
        if name in workflows and (name not in latest or run["id"] > latest[name]["id"]):
            latest[name] = run
    if all(name in latest and latest[name]["status"] == "completed" for name in workflows):
        return "done", latest
    return ("timeout" if age_hours >= timeout_hours else "running"), latest


def verdict(latest):
    """"ready" when every required run concluded success, else "failed"."""
    return "ready" if all(run["conclusion"] == "success" for run in latest.values()) else "failed"


def candidate_line(target):
    return 'beta' if target == 'main' else target.replace('/', '-')


def readiness_text(kind, sha, tree, build, branch, source_url, ready_url, marker, pr, run_url, target):
    sdk = 'AMD codegen' if kind == 'amd' else 'core'
    fork = 'facebookexperimental/llvm-project'
    if pr['url']:
        link = (f"- Draft PR: {pr['url']}, updating the {sdk} pin from `{pr['old'][:8]}` to `{sha[:8]}` "
                f"([LLVM changes]({compare_url(fork, pr['old'], sha)})).")
    else:
        link = f'- Draft PR: not created; see the [failed run]({run_url}), fix the cause and rerun the workflow.'
    return '\n'.join([
        marker, '', f'A validated {sdk} LLVM SDK is ready for `{target}`.', '', link,
        f'- LLVM source: [`{sha[:12]}`](https://github.com/{fork}/commit/{sha}) on `{branch}`, tree `{tree}`, '
        f'packaging revision `{build}`.', f'- [Source record]({source_url}) and [SDK validation record]({ready_url}).',
        '', '## Action items', '', '- [ ] Review the Triton GPU tests in the draft PR checks.',
        *(['- [ ] Review the TLX.ops perf smoke comment on the draft PR.'] if target == 'main' else []),
        '- [ ] If the checks are acceptable, mark the PR ready for review, then import and land it.',
        '- [ ] If Triton does not build or pass with this pin, prepare a combined source and pin change instead of '
        'landing the pin-only PR.', '- [ ] After landing, confirm the exported pin selects this bundle, then close '
        'this issue.', '', 'A newer bundle closes this issue and its PR while the PR is still a draft. Mark the PR '
        'ready for review to keep it. This issue does not authorize landing.', ''
    ])


def llvm_changes(compare):
    """How the LLVM source moved from the pin, and the commits that show it: every new commit on the same base, only
    the Meta changes on a new base, and none for a rollback or a rebuild of the same commit."""
    status = compare['status']
    commits = [(c['sha'], c['commit']['message'].split('\n')[0].strip())
               for c in compare['commits']] if status in ('ahead', 'diverged') else []
    commits = [(sha, title) for sha, title in commits if not title.startswith('fbshipit-source-id:')]
    if status == 'diverged':
        commits = [(sha, title)
                   for sha, title in commits
                   if title.lower().startswith('[triton') and 'Vendor LLVM' not in title and 'Prune' not in title]
    return status, commits


def llvm_change_lines(fork, old_sha, new_sha, compare):
    status, commits = llvm_changes(compare)
    if status == 'identical':
        return ['The LLVM source is unchanged; only the packaging revision changes.']
    link = f'[LLVM changes since the current pin]({compare_url(fork, old_sha, new_sha)})'
    if status == 'behind':
        return [f"{link} roll back {compare['behind_by']} commits."]
    head = (f'{link}, on the same LLVM base:'
            if status == 'ahead' else f'{link} move to a new LLVM base. Meta changes on the new branch:')
    return [head, '', *[_fork_change(fork, sha, title) for sha, title in commits]]


def candidate_text(kind, branch, old, source, ready_url, base_sha, compare, target):
    """Draft-candidate text in the updater's Summary/Test Plan format."""
    sha, build = source['llvm_sha'], source['build_number']
    fork = 'facebookexperimental/llvm-project'
    title = f'[Meta LLVM] {kind} bundle candidate: {old["llvm_hash"][:8]} to {sha[:8]}'
    if target != 'main':
        title = f'[{target}] {title}'
    sdk, other = ('AMD codegen', 'core LLVM') if kind == 'amd' else ('core', 'AMD codegen')
    problem = (f'Triton uses the {sdk} LLVM SDK at `{old["llvm_hash"][:8]}`. The exported `{branch}` branch has '
               f'moved to `{sha[:8]}`, which Triton has not been tested with.')
    solution = (f'Update the {sdk} LLVM SDK pin to `{sha[:8]}`, packaging revision {build}, with its published archive '
                f'checksums. The {other} pin and the Triton sources are unchanged.')
    test = 'All required SDKs passed relocation, compile, link and run checks. These checks do not build or test Triton.'
    checks = [('Triton GPU tests', 'Starts after this PR is created; results appear in the PR checks')]
    if target == 'main':
        checks.append(('TLX.ops perf smoke', 'Starts after this PR is created; results are posted as a PR comment'))
    test_names = 'Triton GPU tests and perf smoke' if target == 'main' else 'Triton GPU tests'
    marker = f'<!-- llvm-candidate {candidate_line(target)}/{kind}/{sha}/{build}/{base_sha} -->'
    body = '\n'.join([
        '# Summary:', '', '**Problem**', '', problem, '', '**Solution**', '', solution, '',
        *llvm_change_lines(fork, old['llvm_hash'], sha, compare), '', '# Test Plan:', '',
        f'All required SDKs passed relocation, compile, link and run checks ([SDK validation record]({ready_url})). '
        'These checks do not build or test Triton.', '', *_job_block(checks), '',
        f'Keep this PR in draft until the {test_names} results are reviewed. A newer bundle closes it '
        'while it is a draft; mark it ready for review to keep it.', '', marker
    ])
    commit = '\n'.join([
        title, '', 'Summary:', '**Problem**', '',
        textwrap.fill(problem, 72), '', '**Solution**', '',
        textwrap.fill(solution, 72), '', 'Test Plan:', '',
        textwrap.fill(test, 72), f'{test_names} run on the draft PR.'
    ])
    return title, commit, body


def _date(release):
    return release["published_at"][:10]


def _release_line(release):
    return (f"Release: `{release['tag_name']}`, built from fork commit `{release['target_commitish'][:12]}`, "
            f"published {release['published_at'].replace('T', ' ').rstrip('Z')} UTC.")


def _runs_line(latest):
    return ", ".join(f"[{name}]({run['html_url']})" for name, run in sorted(latest.items())) or "none started"


def issue_title(target, release, kind="ready"):
    """Tracking issue title; names the outcome, the release and the day it was published."""
    outcome = {"ready": "Bump ready", "failed": "Bump failed verify", "timeout": "Bump failed verify (timed out)"}
    return f"[Meta LLVM] {outcome[kind]}: {target} to {release['tag_name']} ({_date(release)})"


def issue_body(repo, target, title, body, release, sha, latest, fork, log, compare, jobs):
    """Ready issue: the fork changes, the GPU result and the command a person runs to open the PR.

    A person opens the PR because the Meta CLA check and the fbsource importer accept only
    PR authors with a CLA on file; the bot account has none.
    """
    bot_branch = bot_branch_for(target)
    gh_cmd = (f"gh pr create -R {repo} --base {target} --head {bot_branch} \\\n"
              f"  --title '{title}' --body-file - <<'PR_BODY'\n{body}\nPR_BODY")
    lines = [
        issue_marker(target),
        result_marker("ready", sha),
        f"A Meta LLVM bump for `{target}` passed GPU verification on `{bot_branch}` at `{sha[:12]}` "
        f"([view the change](https://github.com/{repo}/compare/{target}...{bot_branch})).",
        "",
        _release_line(release),
        "",
        *_fork_changes(fork, log, compare),
        "",
        f"GPU runs: {_runs_line(latest)}.",
        "",
        *_job_block(jobs),
    ]
    return "\n".join(lines + [
        "",
        "Open its PR (a person must open it, since the Meta CLA check reads the PR author), then import and "
        "land it as usual. The PR skips the GPU suites, since this commit already passed them:",
        "",
        "````",  # Four backticks: the PR body inside has its own fences.
        gh_cmd,
        "````",
        "",
        "The bot leaves the branch alone from here; a newer fork release replaces this bump only while no PR is "
        f"open. This issue closes when the PR opens or `{target}` pins the release.",
    ])


def failed_body(repo, target, release, sha, latest, failed, timeout_hours=None):
    """Failed issue: what failed or is stuck, and how to retry. No PR command."""
    bot_branch = bot_branch_for(target)
    kind = "timeout" if timeout_hours else "failed"
    lines = [issue_marker(target), result_marker(kind, sha)]
    if timeout_hours:
        lines.append(f"GPU verification of the `{target}` bump on `{bot_branch}` at `{sha[:12]}` is still queued "
                     f"or running after {timeout_hours}h.")
    else:
        lines.append(f"GPU verification of the `{target}` bump on `{bot_branch}` at `{sha[:12]}` failed.")
    lines += ["", _release_line(release), "", f"GPU runs: {_runs_line(latest)}."]
    if failed:
        lines.append(f"Failed jobs: {', '.join(f'`{job}`' for job in failed)}.")
    lines.append("")
    if timeout_hours:
        lines.append("The bot holds newer releases for this line until these runs end. Cancel or re-run them by "
                     "hand if they are stuck; if no run started, check the line's push trigger.")
    else:
        ids = " ".join(str(run["id"]) for run in latest.values() if run["conclusion"] in BAD_CONCLUSIONS)
        lines.append(f"Re-run the failed jobs with `gh run rerun --failed -R {repo} <id>` (runs: {ids or 'none'}). "
                     "If they pass, the bot replaces this issue with a ready one. A newer fork release also "
                     "replaces this bump.")
    return "\n".join(lines)
