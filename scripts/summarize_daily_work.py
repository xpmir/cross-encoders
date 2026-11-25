"""Summarize daily git/worktree commits and wiki updates into Obsidian Daily Notes.

Generates a Mermaid ``gitGraph`` diagram plus a branch-grouped commit list and
links to recently modified ``.gemini/wiki`` notes, optionally writing directly
into ``Daily/YYYY-MM-DD.md`` (created from ``Templates/Daily.md`` if missing).
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_WIKI_DIR = Path(".gemini/wiki")
GIT_ACTIVITY_HEADING = "## Git & Worktree Activity"


@dataclass(frozen=True)
class CommitInfo:
    """Metadata for a single git commit."""

    sha: str
    short_sha: str
    parents: tuple[str, ...]
    author: str
    timestamp: str
    subject: str
    branch: str


@dataclass(frozen=True)
class WorktreeInfo:
    """Git worktree entry mapping branch name to path."""

    path: Path
    branch: Optional[str]


def detect_main_repo_root(start: Path) -> Path:
    """Return the main repository root (stripping ``/.worktrees/<name>`` if inside one)."""
    out = subprocess.check_output(
        ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
        text=True,
    ).strip()
    top = Path(out).resolve()
    parts = top.parts
    if ".worktrees" in parts:
        idx = parts.index(".worktrees")
        return Path(*parts[:idx])
    return top


def list_worktrees(repo_root: Path) -> list[WorktreeInfo]:
    """Return all git worktrees and their checked-out branch names."""
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "worktree", "list", "--porcelain"],
        text=True,
    )
    worktrees: list[WorktreeInfo] = []
    cur_path: Optional[Path] = None
    cur_branch: Optional[str] = None

    for line in out.splitlines():
        if line.startswith("worktree "):
            if cur_path is not None:
                worktrees.append(WorktreeInfo(cur_path, cur_branch))
            cur_path = Path(line.split(" ", 1)[1]).resolve()
            cur_branch = None
        elif line.startswith("branch refs/heads/"):
            cur_branch = line.removeprefix("branch refs/heads/").strip()

    if cur_path is not None:
        worktrees.append(WorktreeInfo(cur_path, cur_branch))
    return worktrees


def list_local_branches(repo_root: Path) -> list[str]:
    """Return all local branch names with ``main``/``master`` ordered first."""
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "for-each-ref", "--format=%(refname:short)", "refs/heads"],
        text=True,
    )
    branches = [b.strip() for b in out.splitlines() if b.strip()]
    priority = {"main": 0, "master": 1}
    return sorted(branches, key=lambda b: (priority.get(b, 2), b))


def collect_commits(
    repo_root: Path,
    target_date: dt.date,
    days: int = 1,
) -> list[CommitInfo]:
    """Collect commits across all local branches within ``[target_date - days + 1, target_date]``."""
    since_date = target_date - dt.timedelta(days=days - 1)
    since_str = f"{since_date.isoformat()} 00:00:00"
    until_str = f"{target_date.isoformat()} 23:59:59"

    branches = list_local_branches(repo_root)
    seen_shas: set[str] = set()
    commits: list[CommitInfo] = []

    fmt = "%H%x1f%h%x1f%P%x1f%an%x1f%ad%x1f%s"
    for branch in branches:
        # On feature branches, exclude commits already reachable from main/master if present
        rev_spec = branch
        if branch not in {"main", "master"}:
            base = "main" if "main" in branches else ("master" if "master" in branches else None)
            if base is not None:
                rev_spec = f"{base}..{branch}"

        out = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo_root),
                "log",
                rev_spec,
                "--reverse",
                "--topo-order",
                f"--since={since_str}",
                f"--until={until_str}",
                "--date=format:%Y-%m-%d %H:%M",
                f"--format={fmt}",
            ],
            text=True,
        )
        for line in out.splitlines():
            if not line.strip():
                continue
            sha, short_sha, parents_str, author, timestamp, subject = line.split("\x1f", 5)
            if sha in seen_shas:
                continue
            seen_shas.add(sha)
            parents = tuple(p for p in parents_str.split() if p)
            commits.append(
                CommitInfo(
                    sha=sha,
                    short_sha=short_sha,
                    parents=parents,
                    author=author,
                    timestamp=timestamp,
                    subject=subject,
                    branch=branch,
                )
            )

    commits.sort(key=lambda c: c.timestamp)
    return commits


def _sanitize_mermaid_id(text: str, max_len: int = 56) -> str:
    cleaned = text.replace('"', "'").replace("`", "'").replace("\n", " ").strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    return cleaned


def _sanitize_branch_name(branch: str) -> str:
    return re.sub(r"[^A-Za-z0-9_/-]", "-", branch)


def build_mermaid_git_graph(commits: list[CommitInfo]) -> str:
    """Render a Mermaid ``gitGraph`` block from chronological branch commits."""
    if not commits:
        return ""

    lines = ["```mermaid", "gitGraph"]
    active_branch = "main"
    created_branches = {"main", "master"}
    sha_to_branch = {c.sha: c.branch for c in commits}

    # Ensure at least one commit exists on main before branching in Mermaid gitGraph
    has_main_commit = any(c.branch in {"main", "master"} for c in commits)
    if not has_main_commit:
        lines.append('    commit id: "base"')

    for commit in commits:
        target_branch = _sanitize_branch_name(commit.branch)
        if target_branch in {"main", "master"}:
            target_branch = "main"

        if target_branch != active_branch:
            if target_branch not in created_branches:
                lines.append(f"    branch {target_branch}")
                created_branches.add(target_branch)
            lines.append(f"    checkout {target_branch}")
            active_branch = target_branch

        label = _sanitize_mermaid_id(f"{commit.short_sha}: {commit.subject}")
        lines.append(f'    commit id: "{label}"')

        if len(commit.parents) > 1:
            merged_branch = sha_to_branch.get(commit.parents[1])
            if merged_branch:
                merged_sanitized = _sanitize_branch_name(merged_branch)
                if merged_sanitized in created_branches and merged_sanitized != active_branch:
                    lines.append(f"    merge {merged_sanitized}")

    lines.append("```")
    return "\n".join(lines)


def render_git_activity_section(
    commits: list[CommitInfo],
    worktrees: list[WorktreeInfo],
) -> str:
    """Render the complete Markdown body for ``## Git & Worktree Activity``."""
    worktree_branches = {wt.branch for wt in worktrees if wt.branch and ".worktrees" in wt.path.parts}
    parts: list[str] = []

    if commits:
        parts.append(build_mermaid_git_graph(commits))
        by_branch: dict[str, list[CommitInfo]] = {}
        for c in commits:
            by_branch.setdefault(c.branch, []).append(c)

        branch_lines: list[str] = []
        for branch, branch_commits in by_branch.items():
            wt_badge = " *(worktree)*" if branch in worktree_branches else ""
            branch_lines.append(f"- **`{branch}`**{wt_badge}")
            for c in branch_commits:
                branch_lines.append(f"  - `{c.short_sha}` {c.subject} *({c.author}, {c.timestamp})*")
        parts.append("\n".join(branch_lines))
    else:
        parts.append("- *No commits recorded in this window.*")

    return "\n\n".join(parts)


def upsert_daily_note(
    wiki_dir: Path,
    target_date: dt.date,
    section_body: str,
    branches: list[str],
) -> Path:
    """Create ``Daily/YYYY-MM-DD.md`` if missing and replace ``## Git & Worktree Activity``."""
    daily_dir = wiki_dir / "Daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    daily_path = daily_dir / f"{target_date.isoformat()}.md"

    if daily_path.exists():
        text = daily_path.read_text(encoding="utf-8")
    else:
        template_path = wiki_dir / "Templates" / "Daily.md"
        if not template_path.exists():
            raise FileNotFoundError(f"Missing daily template: {template_path}")
        text = template_path.read_text(encoding="utf-8").replace("{{date}}", target_date.isoformat())
        if branches:
            branch_yaml = "[" + ", ".join(branches) + "]"
            text = text.replace("branches: []", f"branches: {branch_yaml}", 1)

    pattern = re.compile(
        rf"({re.escape(GIT_ACTIVITY_HEADING)}\n)(.*?)(?=\n## |\Z)",
        re.DOTALL,
    )
    replacement = f"{GIT_ACTIVITY_HEADING}\n{section_body}\n"
    if pattern.search(text):
        updated = pattern.sub(lambda _: replacement, text, count=1)
    else:
        updated = text.rstrip() + f"\n\n{replacement}"

    daily_path.write_text(updated, encoding="utf-8")
    return daily_path


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for daily work summarization."""
    parser = argparse.ArgumentParser(description="Summarize daily git/worktree & wiki activity.")
    parser.add_argument(
        "--date",
        default=dt.date.today().isoformat(),
        help="Target date YYYY-MM-DD (default: today)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help="Number of days to include in git graph window (default: 1)",
    )
    parser.add_argument(
        "--wiki-dir",
        type=Path,
        default=DEFAULT_WIKI_DIR,
        help="Path to Obsidian wiki vault (default: .gemini/wiki)",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Main repository root path")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write/update Daily/YYYY-MM-DD.md in the wiki vault",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    target_date = dt.date.fromisoformat(args.date)
    repo_root = (args.repo_root or detect_main_repo_root(Path.cwd())).resolve()
    wiki_dir = args.wiki_dir if args.wiki_dir.is_absolute() else (repo_root / args.wiki_dir)

    commits = collect_commits(repo_root, target_date=target_date, days=args.days)
    worktrees = list_worktrees(repo_root)
    body = render_git_activity_section(commits, worktrees)

    if args.write:
        active_branches = sorted({c.branch for c in commits})
        out_path = upsert_daily_note(wiki_dir, target_date, body, active_branches)
        logger.info("Updated daily note %s (%d commits)", out_path, len(commits))
    else:
        print(f"{GIT_ACTIVITY_HEADING}\n{body}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
