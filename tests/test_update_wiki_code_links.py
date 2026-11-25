"""Tests for scripts/update_wiki_code_links.py."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.update_wiki_code_links import main


def _write_sample_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    src = repo / "src" / "pkg"
    src.mkdir(parents=True)
    py_file = src / "mod.py"
    py_file.write_text(
        "\n".join(
            [
                '"""Sample module."""',
                "",
                "def top_func(x: int) -> int:",
                "    return x + 1",
                "",
                "class Alpha:",
                "    def unique_method(self) -> None:",
                "        pass",
                "",
                "    def shared(self) -> None:",
                "        pass",
                "",
                "class Beta:",
                "    def shared(self) -> None:",
                "        pass",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    wiki = repo / ".gemini" / "wiki"
    wiki.mkdir(parents=True)
    return repo, wiki


def test_updates_file_links_to_vscode_and_github(tmp_path: Path) -> None:
    repo, wiki = _write_sample_repo(tmp_path)
    note = wiki / "note.md"
    note.write_text(
        "\n".join(
            [
                f"- [`top_func(x)`](file://{repo.as_posix()}/src/pkg/mod.py#L999-L1005)",
                f"- [`Alpha.unique_method`](file://{repo.as_posix()}/src/pkg/mod.py#L1)",
                f"- [`src/pkg/mod.py`](file://{repo.as_posix()}/src/pkg/mod.py#L6-L11)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = main(["--root", str(wiki), "--repo-root", str(repo), "--target", "vscode"])
    assert rc == 0
    text = note.read_text(encoding="utf-8")
    assert f"[`top_func(x)`](vscode://file{repo.as_posix()}/src/pkg/mod.py:3)" in text
    assert f"[`Alpha.unique_method`](vscode://file{repo.as_posix()}/src/pkg/mod.py:7)" in text
    assert f"[`src/pkg/mod.py`](vscode://file{repo.as_posix()}/src/pkg/mod.py:6)" in text

    rc_gh = main(
        [
            "--root",
            str(wiki),
            "--repo-root",
            str(repo),
            "--target",
            "github",
            "--github-repo",
            "xpmir/cross-encoders",
            "--ref",
            "main",
        ]
    )
    assert rc_gh == 0
    gh_text = note.read_text(encoding="utf-8")
    assert (
        "[`top_func(x)`](https://github.com/xpmir/cross-encoders/blob/main/src/pkg/mod.py#L3-L4)"
        in gh_text
    )
    assert (
        "[`Alpha.unique_method`](https://github.com/xpmir/cross-encoders/blob/main/src/pkg/mod.py#L7-L8)"
        in gh_text
    )


def test_frontmatter_branch_resolves_worktree_and_falls_back(tmp_path: Path) -> None:
    repo, wiki = _write_sample_repo(tmp_path)
    wt_mod = repo / ".worktrees" / "feat-x" / "src" / "pkg" / "mod.py"
    wt_mod.parent.mkdir(parents=True)
    wt_mod.write_text(
        "\n".join(
            [
                "# extra header line 1",
                "# extra header line 2",
                "def top_func(x: int) -> int:",
                "    return x + 2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    note = wiki / "plan.md"
    note.write_text(
        "---\n"
        "branch: feat-x\n"
        "---\n"
        f"- [`top_func`](file://{repo.as_posix()}/src/pkg/mod.py#L1)\n",
        encoding="utf-8",
    )

    assert main(["--root", str(wiki), "--repo-root", str(repo), "--target", "vscode"]) == 0
    assert (
        f"[`top_func`](vscode://file{repo.as_posix()}/.worktrees/feat-x/src/pkg/mod.py:3)"
        in note.read_text(encoding="utf-8")
    )

    # Simulate worktree cleanup -> automatically falls back to main repo
    wt_mod.unlink()
    assert main(["--root", str(wiki), "--repo-root", str(repo), "--target", "vscode"]) == 0
    assert f"[`top_func`](vscode://file{repo.as_posix()}/src/pkg/mod.py:3)" in note.read_text(
        encoding="utf-8"
    )


def test_ambiguous_or_missing_symbol_warns_and_check_fails(
    tmp_path: Path, caplog: object
) -> None:
    repo, wiki = _write_sample_repo(tmp_path)
    note = wiki / "warn.md"
    original = (
        f"- [`shared`](vscode://file{repo.as_posix()}/src/pkg/mod.py:10)\n"
        f"- [`missing_fn`](vscode://file{repo.as_posix()}/src/pkg/mod.py:1)\n"
    )
    note.write_text(original, encoding="utf-8")

    with caplog.at_level(logging.WARNING):  # type: ignore[attr-defined]
        rc = main(
            ["--root", str(wiki), "--repo-root", str(repo), "--target", "vscode", "--check"]
        )

    assert rc == 1
    assert "ambiguous method 'shared'" in caplog.text  # type: ignore[attr-defined]
    assert "symbol 'missing_fn' not found" in caplog.text  # type: ignore[attr-defined]
    assert note.read_text(encoding="utf-8") == original
