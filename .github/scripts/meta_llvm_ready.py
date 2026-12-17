import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote

from meta_llvm_assets import (BRANCHES, FORK, bundle_complete, github_json, published_assets, read_json_asset,
                              recover_starters, release_assets, required_platforms, source_record)
from meta_llvm_bump import candidate_line, candidate_text, readiness_text

REPOSITORY = 'facebookexperimental/triton'
LABEL = 'llvm-bundle-ready'


class BundleNotReady(ValueError):
    pass


def ready_name(kind, sha, build):
    prefix = 'llvm' if kind == 'core' else 'amd-llvm'
    return f'{prefix}-{sha[:8]}-{build}.ready.json'


def validate_sdk_records(source, sums, records):
    if set(records) != set(sums):
        raise ValueError('Ready record lacks SDK validation provenance')
    for platform, digest in sums.items():
        record = records[platform]
        if (record.get('schema_version') != 1 or record.get('source') != source or record.get('platform') != platform
                or record.get('sha256') != digest):
            raise ValueError('SDK validation provenance differs from the bundle')
        if not re.fullmatch(r'https://github\.com/facebookexperimental/triton/actions/runs/[0-9]+', record.get(
                'run', '')):
            raise ValueError('SDK validation has an invalid run')
        if type(record.get('attempt')) is not int or record['attempt'] < 1:
            raise ValueError('SDK validation has an invalid attempt')
        if not re.fullmatch(r'[0-9a-f]{40}', record.get('workflow_sha', '')):
            raise ValueError('SDK validation has an invalid workflow revision')


def ready_receipt(repo, kind, sha, tree, build, assets, platforms):
    asset = assets.get(ready_name(kind, sha, build))
    if asset is None:
        return None
    receipt = read_json_asset(repo, asset)
    expected = source_record(kind, sha, tree, build)
    prefix = 'llvm' if kind == 'core' else 'amd-llvm'
    if receipt.get('schema_version') != 1 or receipt.get('source') != expected:
        raise ValueError('Ready record has mismatched source provenance')
    sums = {
        platform: assets[f'{prefix}-{sha[:8]}-{platform}-{build}.tar.gz']['digest'].removeprefix('sha256:')
        for platform in platforms
    }
    if receipt.get('sha256sum') != sums:
        raise ValueError('Ready record has mismatched platform digests')
    if not re.fullmatch(r'https://github\.com/facebookexperimental/triton/actions/runs/[0-9]+',
                        receipt.get('build_run', '')):
        raise ValueError('Ready record has an invalid build run')
    if not re.fullmatch(r'[0-9a-f]{40}', receipt.get('workflow_sha', '')):
        raise ValueError('Ready record has an invalid workflow revision')
    if type(receipt.get('publication_attempt')) is not int or receipt['publication_attempt'] < 1:
        raise ValueError('Ready record has an invalid publication attempt')
    validate_sdk_records(expected, sums, receipt.get('sdk_validation', {}))
    return receipt


def publish_receipt(repo, source, platforms, validated_dir, run, attempt, workflow_sha):
    _, raw = release_assets(repo, 'meta-llvm')
    assets = published_assets(raw)
    kind, sha, build = source['kind'], source['llvm_sha'], source['build_number']
    if not bundle_complete(kind, sha, source['llvm_tree'], assets, platforms, build):
        raise ValueError('Bundle is incomplete after publication')
    name = ready_name(kind, sha, build)
    if ready_receipt(repo, kind, sha, source['llvm_tree'], build, assets, platforms):
        return
    prefix = 'llvm' if kind == 'core' else 'amd-llvm'
    sums, records = {}, {}
    for platform in platforms:
        archive = f'{prefix}-{sha[:8]}-{platform}-{build}.tar.gz'
        digest = assets[archive]['digest'].removeprefix('sha256:')
        if (validated_dir / f'{archive}.sha256').read_text() != f'{digest}  {archive}\n':
            raise ValueError(f'{archive}: SDK validation did not use the published archive')
        sums[platform] = digest
        records[platform] = json.loads((validated_dir / f'{archive}.validation.json').read_text())
    validate_sdk_records(source, sums, records)
    receipt = {
        'schema_version': 1, 'source': source, 'sha256sum': sums, 'build_run': run, 'publication_attempt': attempt,
        'workflow_sha': workflow_sha, 'sdk_validation': records
    }
    path = validated_dir / name
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
    recover_starters(repo, raw, {name})
    subprocess.run(['gh', 'release', 'upload', 'meta-llvm', str(path), '--repo', repo], check=True)


def validated_candidate(repo, candidate, platforms):
    kind, sha, tree, build = candidate['kind'], candidate['llvm_sha'], candidate['llvm_tree'], int(
        candidate['build_number'])
    branch = BRANCHES[candidate['target']][kind]
    tip = github_json(f'repos/{FORK}/branches/{branch}')['commit']
    if tip['sha'] != sha:
        return None
    if tip['commit']['tree']['sha'] != tree:
        raise ValueError('Candidate tree differs from the LLVM commit')
    _, raw = release_assets(repo, 'meta-llvm')
    assets = published_assets(raw)
    if not bundle_complete(kind, sha, tree, assets, platforms, build):
        raise BundleNotReady('Cannot hand off an incomplete bundle')
    receipt = ready_receipt(repo, kind, sha, tree, build, assets, platforms)
    if receipt is None:
        raise BundleNotReady('Cannot hand off a bundle without successful SDK validation')
    return assets, receipt


def issue_marker(kind, sha, build, target='main'):
    return f'<!-- llvm-bundle-ready {candidate_line(target)}/{kind}/{sha}/{build} -->'


def existing_issue(repo, marker):
    pages = github_json(f'repos/{repo}/issues?state=all&per_page=100', paginate=True)
    return next((issue['html_url']
                 for page in pages
                 for issue in page
                 if 'pull_request' not in issue and marker in (issue.get('body') or '')), None)


def claim_issue_creation(repo, kind, sha, build, marker, target='main'):
    # INVARIANT: the caller holds the candidate handoff workflow lock.
    suffix = '' if target == 'main' else f'-{candidate_line(target)}'
    name = ready_name(kind, sha, build).replace('.ready.json', f'{suffix}.issue-request.json')
    intent = {'schema_version': 1, 'candidate': marker}
    _, raw = release_assets(repo, 'meta-llvm')
    assets = {asset['name']: asset for asset in raw}
    if name in assets:
        if read_json_asset(repo, assets[name]) != intent:
            raise ValueError('Issue submission intent has a different candidate')
        raise RuntimeError('Previous issue-create outcome is unresolved; verify it before retrying creation')
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / name
        path.write_text(json.dumps(intent, sort_keys=True) + '\n')
        result = subprocess.run(
            ['gh', 'release', 'upload', 'meta-llvm', str(path), '--repo', repo], capture_output=True, text=True)
        result.check_returncode()
    return name, intent


def clear_rejected_issue_intent(repo, name, intent):
    _, raw = release_assets(repo, 'meta-llvm')
    asset = published_assets(raw).get(name)
    if asset is not None and read_json_asset(repo, asset) == intent:
        github_json(f"repos/{repo}/releases/assets/{asset['id']}", method='DELETE')


def ensure_issue(repo, candidate, platforms, pr):
    validated = validated_candidate(repo, candidate, platforms)
    if validated is None:
        return 'Candidate superseded before readiness notification'
    assets, _ = validated
    kind, sha, build = candidate['kind'], candidate['llvm_sha'], int(candidate['build_number'])
    target = candidate['target']
    marker = issue_marker(kind, sha, build, target)
    existing = existing_issue(repo, marker)
    if existing:
        return existing
    if github_json(f'repos/{repo}/labels/{LABEL}', missing_ok=True) is None:
        github_json(
            f'repos/{repo}/labels', method='POST', payload={
                'name': LABEL, 'color': '5319e7', 'description': 'Validated LLVM bundle with a draft candidate PR'
            })
    prefix = 'llvm' if kind == 'core' else 'amd-llvm'
    body = readiness_text(kind, sha, candidate['llvm_tree'], build, BRANCHES[target][kind],
                          assets[f'{prefix}-{sha[:8]}-{build}.source.json']['browser_download_url'],
                          assets[ready_name(kind, sha, build)]['browser_download_url'], marker, pr,
                          os.environ.get('RUN_URL', ''), target)
    name, intent = claim_issue_creation(repo, kind, sha, build, marker, target)
    try:
        return github_json(
            f'repos/{repo}/issues', method='POST', payload={
                'title': f'[LLVM bundle ready] {candidate_line(target)} {kind} {sha} build {build}', 'body': body,
                'labels': [LABEL]
            })['html_url']
    except subprocess.CalledProcessError as error:
        existing = existing_issue(repo, marker)
        if existing:
            return existing
        if (error.stderr or '').rstrip().endswith(tuple(f'(HTTP {s})' for s in (401, 403, 404, 422))):
            clear_rejected_issue_intent(repo, name, intent)
        raise


def read_manifest(repo, path, ref):
    obj = github_json(f'repos/{repo}/contents/{path}?ref={quote(ref, safe="")}')
    manifest = json.loads(base64.b64decode(obj['content']))
    if type(manifest['build_number']) is not int:
        raise ValueError('Meta LLVM packaging revision must be an integer')
    return manifest


def dispatch_consumer_tests(repo, kind, branch, pr, target):
    # The AMD SDK only builds the AMD codegen library, so NVIDIA GPUs cannot observe it.
    platforms = {'platforms': 'mi350'} if kind == 'amd' else {}
    workflows = {'gpu-tests.yml': platforms}
    if target == 'main':
        workflows['tlx-ops-perf-smoke.yml'] = {'pr': str(pr), **platforms}
    for workflow, inputs in workflows.items():
        github_json(f'repos/{repo}/actions/workflows/{workflow}/dispatches', method='POST',
                    payload={'ref': branch, 'inputs': inputs})
        print(f'Dispatched {workflow} on {branch}', flush=True)


def close_older_drafts(repo, kind, branch, replacement, target='main'):
    """Close the kind's other draft candidates and their readiness issues; a PR marked ready for review stays."""
    pages = github_json(f'repos/{repo}/pulls?state=open&per_page=100', paginate=True)
    pulls = [pull for page in pages for pull in page]
    issues = [
        issue for page in github_json(f'repos/{repo}/issues?labels={LABEL}&state=open&per_page=100', paginate=True)
        for issue in page
    ]
    note = {'body': f'Superseded by #{replacement}, which proposes a newer bundle.'}
    scope = re.escape(candidate_line(target))
    candidate_marker = re.compile(rf'<!-- llvm-candidate {scope}/(core|amd)/([0-9a-f]{{40}})/([0-9]+)/')
    for pull in pulls:
        match = candidate_marker.search(pull.get('body') or '')
        if (not pull['draft'] or pull['base']['ref'] != target or match is None or match.group(1) != kind
                or pull['head']['ref'] == branch or not pull['head']['ref'].startswith('scratch/llvm-canary/')):
            continue
        marker = issue_marker(*match.groups(), target)
        for item in [pull] + [issue for issue in issues if marker in (issue.get('body') or '')]:
            github_json(f"repos/{repo}/issues/{item['number']}/comments", method='POST', payload=note)
            github_json(f"repos/{repo}/issues/{item['number']}", method='PATCH', payload={'state': 'closed'})
        print(f"Closed superseded candidate #{pull['number']}", flush=True)


def describe_candidate(kind, old, receipt, assets, base, target):
    sha, build = receipt['source']['llvm_sha'], receipt['source']['build_number']
    # One compare call lists only the newest 250 commits, which still holds every Meta change after a base move.
    compare = github_json(f"repos/{FORK}/compare/{old['llvm_hash']}...{sha}")
    return candidate_text(kind, BRANCHES[target][kind], old, receipt['source'],
                          assets[ready_name(kind, sha, build)]['browser_download_url'], base, compare, target)


def candidate_manifest(repo, pin, receipt):
    source = receipt['source']
    manifest = dict(pin, llvm_hash=source['llvm_sha'], build_number=source['build_number'],
                    release_base_url=f'https://github.com/{repo}/releases/download/meta-llvm',
                    sha256sum=receipt['sha256sum'])
    manifest.pop('based_on_oai_llvm_hash', None)
    return manifest


def write_candidate_commit(repo, path, manifest, base, parents, message):
    parent = github_json(f'repos/{repo}/git/commits/{base}')
    blob = github_json(f'repos/{repo}/git/blobs', method='POST',
                       payload={'content': json.dumps(manifest, indent=2) + '\n', 'encoding': 'utf-8'})
    tree = github_json(
        f'repos/{repo}/git/trees', method='POST', payload={
            'base_tree': parent['tree']['sha'], 'tree':
            [{'path': path, 'mode': '100644', 'type': 'blob', 'sha': blob['sha']}]
        })
    return github_json(f'repos/{repo}/git/commits', method='POST',
                       payload={'message': message, 'tree': tree['sha'], 'parents': parents})['sha']


def update_candidate(repo, kind, path, base, pull, compare, candidate_base_pin, current_pin, receipt, assets, target):
    head, branch = pull['head']['sha'], pull['head']['ref']
    if (pull['user']['login'] != 'github-actions[bot]' or pull['base']['ref'] != target
            or (pull['head'].get('repo') or {}).get('full_name') != repo
            or [file['filename'] for file in compare['files']] != [path]
            or read_manifest(repo, path, head) != candidate_manifest(repo, candidate_base_pin, receipt)):
        return None
    merge_base = compare['merge_base_commit']['sha']
    old_title, _, old_body = describe_candidate(kind, candidate_base_pin, receipt, assets, merge_base, target)
    number = pull['number']
    latest = github_json(f'repos/{repo}/pulls/{number}')
    if latest['state'] != 'open' or latest['base']['ref'] != target or latest['head']['sha'] != head:
        return None
    manifest = candidate_manifest(repo, current_pin, receipt)
    commit = write_candidate_commit(repo, path, manifest, base, [head, base], f'Refresh LLVM candidate on {target}')
    github_json(f'repos/{repo}/git/refs/heads/{quote(branch, safe="/")}', method='PATCH',
                payload={'sha': commit, 'force': False})
    if latest['title'] == old_title and latest['body'] == old_body:
        title, _, body = describe_candidate(kind, current_pin, receipt, assets, base, target)
        github_json(f'repos/{repo}/pulls/{number}', method='PATCH', payload={'title': title, 'body': body})
    return commit


def refresh_candidate(repo, kind, path, base, current_pin, pull, receipt, assets, target):
    url = pull['html_url']
    head = pull['head']['sha']
    try:
        compare = github_json(f'repos/{repo}/compare/{base}...{head}?per_page=1')
        merge_base = compare['merge_base_commit']['sha']
        if merge_base == base:
            return
        candidate_base_pin = read_manifest(repo, path, merge_base)
    except subprocess.CalledProcessError:
        print(f'::warning::Could not check the LLVM baseline for {url}.', flush=True)
        return
    before = (candidate_base_pin['llvm_hash'], candidate_base_pin['build_number'])
    after = (current_pin['llvm_hash'], current_pin['build_number'])
    if before == after:
        return
    change = f'The LLVM pin on {target} changed from {before[0][:8]} build {before[1]} to {after[0][:8]} build {after[1]}.'
    commit = update_candidate(repo, kind, path, base, pull, compare, candidate_base_pin, current_pin, receipt, assets,
                              target)
    if commit:
        print(f'Refreshed {url}. {change} Reusing the validated LLVM SDK.', flush=True)
        number = pull['number']
        note = (f'{change} Refreshed this PR at [`{commit[:12]}`](https://github.com/{repo}/commit/{commit}) '
                'without rebuilding the LLVM bundle. If this PR was already imported into Phabricator, re-import '
                'the new head into the existing diff before landing.')
        github_json(f'repos/{repo}/issues/{number}/comments', method='POST', payload={'body': note})
        dispatch_consumer_tests(repo, kind, pull['head']['ref'], number, target)
        return
    print(f'::warning::{url}: {change} Refresh the existing candidate and rerun its checks before landing.', flush=True)


def ensure_candidate_pr(repo, candidate, platforms):
    """Create the candidate's draft PR; return {'url', 'old'}, or None when there is nothing to hand off."""
    validated = validated_candidate(repo, candidate, platforms)
    if validated is None:
        print('Candidate superseded before draft PR creation', flush=True)
        return None
    assets, receipt = validated
    kind, sha, build = candidate['kind'], candidate['llvm_sha'], int(candidate['build_number'])
    path = 'cmake/meta-amd-llvm-info.json' if kind == 'amd' else 'cmake/meta-llvm-info.json'
    target = candidate['target']
    base = github_json(f'repos/{repo}/commits/{quote(target, safe="")}')['sha']
    old = read_manifest(repo, path, base)
    if old['llvm_hash'] == sha and old['build_number'] >= build:
        print(f"{target} {kind} already selects bundle {sha[:8]} build {build}; no draft PR needed",
              flush=True)
        return None
    # Branches created before proposals were keyed this way also end in the base commit.
    prefix = '' if target == 'main' else f'{candidate_line(target)}/'
    branch = f'scratch/llvm-canary/{prefix}{kind}-{sha[:8]}-{build}'
    pages = github_json(f'repos/{repo}/pulls?state=open&per_page=100', paginate=True)
    for pull in (pull for page in pages for pull in page):
        if pull['base']['ref'] == target and (pull['head']['ref'] == branch
                                              or pull['head']['ref'].startswith(branch + '-')):
            refresh_candidate(repo, kind, path, base, old, pull, receipt, assets, target)
            return {'url': pull['html_url'], 'old': old['llvm_hash']}
    pages = github_json(
        f'repos/{repo}/pulls?state=closed&base={quote(target, safe="")}&head=facebookexperimental:{quote(branch, safe="")}',
        paginate=True)
    if any(page for page in pages):
        print(f'The candidate PR for {branch} was closed; it will not be recreated', flush=True)
        return None
    title, message, body = describe_candidate(kind, old, receipt, assets, base, target)
    existing = github_json(f'repos/{repo}/git/ref/heads/{branch}', missing_ok=True)
    if existing is None:
        commit = write_candidate_commit(repo, path, candidate_manifest(repo, old, receipt), base, [base], message)
        github_json(f'repos/{repo}/git/refs', method='POST', payload={'ref': 'refs/heads/' + branch, 'sha': commit})
    pull = github_json(f'repos/{repo}/pulls', method='POST',
                       payload={'title': title, 'body': body, 'head': branch, 'base': target, 'draft': True})
    print('Created ' + pull['html_url'], flush=True)
    dispatch_consumer_tests(repo, kind, branch, pull['number'], target)
    close_older_drafts(repo, kind, branch, pull['number'], target)
    return {'url': pull['html_url'], 'old': old['llvm_hash']}


def _failure_detail(error):
    # INVARIANT: keep the gh stderr text intact; callers match on its HTTP status.
    if isinstance(error, subprocess.CalledProcessError):
        call = error.cmd[2] if error.cmd and len(error.cmd) > 2 else 'gh api'
        return f'{call}: {error.stderr}'
    return str(error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['publish', 'handoff'])
    args = parser.parse_args()
    repo = os.environ['GITHUB_REPOSITORY']
    if repo != REPOSITORY:
        raise ValueError('Readiness publication is restricted to the Triton repository')
    platforms = required_platforms()
    if args.action == 'publish':
        publish_receipt(repo, json.loads(os.environ['SOURCE_JSON']), platforms, Path(os.environ['VALIDATED_DIR']),
                        f"https://github.com/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}",
                        int(os.environ['GITHUB_RUN_ATTEMPT']), os.environ['GITHUB_SHA'])
        return
    candidates = json.loads(os.environ['CANDIDATES'])
    failures = []
    for candidate in candidates:
        try:
            try:
                pr = ensure_candidate_pr(repo, candidate, platforms)
            except BundleNotReady:
                raise
            except Exception as error:
                detail = _failure_detail(error)
                print(f"{candidate['target']} {candidate['kind']} candidate PR failed: {detail}", flush=True)
                failures.append(f"{candidate['target']} {candidate['kind']}")
                pr = {'url': None}
            if pr is not None:
                print(ensure_issue(repo, candidate, platforms, pr), flush=True)
        except BundleNotReady as error:
            print(error, flush=True)
        except Exception as error:
            detail = _failure_detail(error)
            print(f"{candidate['target']} {candidate['kind']} handoff failed: {detail}", flush=True)
            failures.append(f"{candidate['target']} {candidate['kind']}")
    if failures:
        raise RuntimeError('Readiness handoff failed for ' + ', '.join(failures))


if __name__ == '__main__':
    main()
