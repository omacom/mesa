#!/usr/bin/env python3
"""Print the Mesa commits whose Flatpak GL payload has to be built, as JSON.

A payload is built once and tagged flatpak-gl-<commit> in the public mesa-ci
package. With --commit only that commit is considered. Without it, the commits
come from the aurora-flatpak-gl pins of the distributions, on main and in their
open pull requests, so a payload is usually there before a package needs it.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

ORG = 'aurora-silicon'
IMAGE = f'{ORG}/mesa-ci'
# Only commits on these branches are built: GitHub also serves commits of
# forks under this repository's name.
BRANCHES = ('aurora-wip', 'rtb-1')
PINS = {
    'alarm-aurora': 'packages/aurora-flatpak-gl/PKGBUILD',
    'debian-aurora': 'sources.json',
    'fedora-aurora': 'sources.json',
    'ubuntu-aurora': 'sources.json',
}
# Pull requests nobody touched for this long are not built ahead.
PR_AGE = 2 * 24 * 3600
SHA = re.compile(r'[0-9a-f]{40}')


def get(url, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def api(path):
    headers = {'Accept': 'application/vnd.github+json'}
    if os.environ.get('GH_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['GH_TOKEN']
    return json.loads(get(f'https://api.github.com/repos/{ORG}/{path}', headers))


def parse_pin(path, text):
    """The Mesa commit a distribution's pin file names, or None."""
    if path.endswith('.json'):
        commit = json.loads(text).get('mesa-aurora', {}).get('commit', '')
    else:
        match = re.search(r'^_commit=([0-9a-f]{40})$', text, re.M)
        commit = match[1] if match else ''
    return commit if SHA.fullmatch(commit) else None


def compare(base, head):
    """Git's relation of head to base: ahead, behind, identical, diverged, or
    None when the repository does not have one of them."""
    try:
        return api(f'mesa/compare/{base}...{head}?per_page=1')['status']
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def pin_at(repo, ref):
    path = PINS[repo]
    try:
        text = get(f'https://raw.githubusercontent.com/{ORG}/{repo}/{ref}/{path}').decode()
        return parse_pin(path, text)
    except (urllib.error.URLError, ValueError) as error:
        print(f'{repo}@{ref}: {error}', file=sys.stderr)
        return None


def pinned_commits():
    commits = []
    since = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() - PR_AGE))
    for repo in PINS:
        shipped = pin_at(repo, 'main')
        found = [shipped]
        for pr in api(f'{repo}/pulls?state=open&sort=updated&direction=desc&per_page=100'):
            if (pr['updated_at'] < since or
                    (pr['head']['repo'] or {}).get('full_name') != f'{ORG}/{repo}'):
                continue
            commit = pin_at(repo, pr['head']['sha'])
            # Skip old pins: branches cut before the last bump, retired releases.
            if commit and commit not in found and compare(shipped, commit) == 'ahead':
                found.append(commit)
        commits += [c for c in found if c and c not in commits]
    return commits


def on_our_branch(commit):
    return any(compare(branch, commit) in ('behind', 'identical') for branch in BRANCHES)


def published(commit):
    token = json.loads(get(f'https://ghcr.io/token?scope=repository:{IMAGE}:pull'))['token']
    accept = ('application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, '
              'application/vnd.docker.distribution.manifest.v2+json')
    try:
        get(f'https://ghcr.io/v2/{IMAGE}/manifests/flatpak-gl-{commit}',
            {'Authorization': f'Bearer {token}', 'Accept': accept})
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit')
    args = parser.parse_args()
    if args.commit:
        if not SHA.fullmatch(args.commit):
            parser.error('--commit needs a full 40-character commit')
        if not on_our_branch(args.commit):
            parser.error(f'{args.commit} is not on {" or ".join(BRANCHES)}')
        wanted = [args.commit]
    else:
        wanted = pinned_commits()
    print(json.dumps([c for c in wanted if not published(c) and on_our_branch(c)]))


if __name__ == '__main__':
    main()
