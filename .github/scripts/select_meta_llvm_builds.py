import json
import os
import re

from meta_llvm_assets import (BRANCHES, BUILD_NUMBER, FORK, bundle_complete, github_json, published_assets,
                              release_assets, required_platforms)


def pending_builds(repo, candidates, raw_assets, platforms, validate_existing=False):
    from meta_llvm_ready import ready_receipt

    assets = published_assets(raw_assets)
    requests = {}
    for candidate in candidates:
        kind, sha, tree, build = candidate['kind'], candidate['llvm_sha'], candidate['llvm_tree'], int(
            candidate['build_number'])
        if re.fullmatch(r'[0-9a-f]{40}', sha) is None:
            raise ValueError(f'{kind}: expected a full immutable LLVM SHA')
        if (validate_existing or not bundle_complete(kind, sha, tree, assets, platforms, build)
                or ready_receipt(repo, kind, sha, tree, build, assets, platforms) is None):
            requests[kind, sha, build] = {key: candidate[key] for key in ('kind', 'llvm_sha', 'build_number')}
    return list(requests.values())


def branch_candidates(kind):
    for target, branches in BRANCHES.items():
        for sdk, branch in branches.items():
            if kind != 'all' and sdk != kind:
                continue
            tip = github_json(f'repos/{FORK}/branches/{branch}')['commit']
            yield {
                'target': target, 'kind': sdk, 'llvm_sha': tip['sha'], 'llvm_tree': tip['commit']['tree']['sha'],
                'build_number': str(BUILD_NUMBER)
            }


def main():
    event = os.environ.get('EVENT_NAME', 'workflow_dispatch')
    candidates = list(branch_candidates(os.environ.get('KIND') or 'all'))
    platforms = required_platforms()
    repo = os.environ['GITHUB_REPOSITORY']
    _, raw = release_assets(repo, 'meta-llvm')
    validate_existing = event == 'workflow_dispatch' and os.environ.get('PUBLISH') == 'false'
    requests = pending_builds(repo, candidates, raw, platforms, validate_existing)
    print(json.dumps(requests))
    with open(os.environ['GITHUB_OUTPUT'], 'a') as output:
        output.write('requests=' + json.dumps(requests) + '\n')
        output.write('candidates=' + json.dumps(candidates) + '\n')


if __name__ == '__main__':
    main()
