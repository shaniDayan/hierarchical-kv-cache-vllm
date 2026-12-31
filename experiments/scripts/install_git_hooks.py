#!/usr/bin/env python3
"""Install the experiment git hooks into this checkout's .git/hooks."""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path


HOOKS = ("pre-commit", "pre-push")


def find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() and (candidate / "experiments").is_dir():
            return candidate
    raise SystemExit(f"could not find repository root from {start}")


def install(repo: Path) -> list[Path]:
    source_dir = repo / "experiments" / "git-hooks"
    dest_dir = repo / ".git" / "hooks"
    dest_dir.mkdir(parents=True, exist_ok=True)
    installed: list[Path] = []
    for name in HOOKS:
        source = source_dir / name
        if not source.is_file():
            raise SystemExit(f"missing hook source: {source}")
        dest = dest_dir / name
        dest.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        mode = dest.stat().st_mode
        dest.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        installed.append(dest)
    return installed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()
    start = Path(__file__).resolve().parent
    repo = args.repo_root.expanduser().resolve() if args.repo_root else find_repo_root(start)
    for path in install(repo):
        print(f"installed {path}")


if __name__ == "__main__":
    main()
