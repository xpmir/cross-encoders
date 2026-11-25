"""Tests for scripts/summarize_daily_work.py."""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.summarize_daily_work import (
    build_mermaid_git_graph,
    collect_commits,
    main,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_repo_with_worktree(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")

    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", 'init: add "README"')

    # Create a secondary worktree branch
    wt_dir = repo / ".worktrees" / "feat-sae"
    _git(repo, "worktree", "add", "-b", "feat-sae", str(wt_dir))
    (wt_dir / "feature.py").write_text("x = 1\n", encoding="utf-8")
    _git(wt_dir, "add", "feature.py")
    _git(wt_dir, "commit", "-m", "feat(sae): implement prototype")

    # Set up minimal wiki + template
    wiki = repo / ".gemini" / "wiki"
    (wiki / "Templates").mkdir(parents=True)
    (wiki / "wiki").mkdir(parents=True)
    (wiki / "wiki" / "mice-sae-training.md").write_text("# SAE\n", encoding="utf-8")
    (wiki / "Templates" / "Daily.md").write_text(
        "---\n"
        'title: "{{date}}"\n'
        'date: "{{date}}"\n'
        "branches: []\n"
        "tags:\n"
        "  - daily\n"
        "---\n\n"
        "# {{date}}\n\n"
        "## Work Log\n\n"
        "## Git & Worktree Activity\n\n"
        "## Next / Open Threads\n- [ ] \n",
        encoding="utf-8",
    )
    return repo, wiki


def test_collect_commits_and_mermaid_graph(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_worktree(tmp_path)
    today = dt.date.today()

    commits = collect_commits(repo, target_date=today, days=1)
    assert [c.branch for c in commits] == ["main", "feat-sae"]

    graph = build_mermaid_git_graph(commits)
    assert "```mermaid\ngitGraph" in graph
    assert "branch feat-sae" in graph
    assert "checkout feat-sae" in graph
    # Quotes in commit message must be escaped so Mermaid doesn't break
    assert "init: add 'README'" in graph


def test_write_daily_note_is_idempotent(tmp_path: Path) -> None:
    repo, wiki = _init_repo_with_worktree(tmp_path)
    today = dt.date.today().isoformat()

    assert (
        main(
            [
                "--date",
                today,
                "--repo-root",
                str(repo),
                "--wiki-dir",
                str(wiki),
                "--write",
            ]
        )
        == 0
    )

    daily_file = wiki / "Daily" / f"{today}.md"
    assert daily_file.exists()
    content = daily_file.read_text(encoding="utf-8")
    assert "branches: [feat-sae, main]" in content
    assert "feat(sae): implement prototype" in content

    # Preserve manual edits in Work Log across re-runs
    content_with_log = content.replace("## Work Log\n", "## Work Log\n- Custom session note\n", 1)
    daily_file.write_text(content_with_log, encoding="utf-8")

    assert (
        main(
            [
                "--date",
                today,
                "--repo-root",
                str(repo),
                "--wiki-dir",
                str(wiki),
                "--write",
            ]
        )
        == 0
    )
    updated = daily_file.read_text(encoding="utf-8")
    assert "- Custom session note" in updated
    assert updated.count("## Git & Worktree Activity") == 1
