#!/usr/bin/env python3
# Branch-only preflight. Never read or log credential values.
import argparse
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--check-only", action="store_true")
p.add_argument("extra_repositories", nargs="*")
args = p.parse_args()


def git(path, *argv, check=True):
    return subprocess.run(
        ["git", "-C", path, *argv], check=check, stdout=subprocess.PIPE, text=True
    )


def auth_keys(path, *options):
    result = git(
        path, "config", *options, "--name-only", "--get-regexp",
        r"^(http\..*extraheader|credential\..*|includeif\..*\.path|include\.path)$",
        check=False,
    )
    if result.returncode not in (0, 1):
        raise SystemExit("Could not verify checkout authentication configuration")
    return set(result.stdout.splitlines())


for checkout in [Path.cwd(), *map(Path, args.extra_repositories)]:
    result = git(checkout, "submodule", "foreach", "--quiet", "--recursive", 'printf "%s\\0" "$PWD"')
    for repo in [checkout, *map(Path, filter(None, result.stdout.split("\0")))]:
        if not args.check_only:
            for key in sorted(auth_keys(repo, "--local", "--no-includes")):
                git(repo, "config", "--local", "--unset-all", key)
        if auth_keys(repo, "--local", "--no-includes") or auth_keys(repo, "--includes"):
            raise SystemExit("Checkout authentication configuration is still present")
print("[torch216-canary] No effective Git checkout credential configuration")
