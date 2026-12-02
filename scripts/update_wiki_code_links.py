"""Refresh and convert code links in Markdown wiki/plan files.

Uses Python's ``ast`` module to resolve exact symbol line ranges and formats
links for VS Code (``vscode://file/...``), local Markdown (``file:///...``),
or GitHub (``https://github.com/.../blob/<ref>/...``).

Supports branch-aware worktree resolution via a note's ``branch:`` YAML
frontmatter property (or ``--branch``), mapping ``.worktrees/<branch>/`` when
present and falling back to the main repository root once merged.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import logging
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import yaml

logger = logging.getLogger(__name__)

TargetFormat = Literal["vscode", "file", "github", "gitlab"]

LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
GITHUB_BLOB_RE = re.compile(
    r"^https://github\.com/([^/]+/[^/]+)/blob/([^/]+)/(.+?)(?:#L(\d+)(?:-L(\d+))?)?$"
)
GITLAB_BLOB_RE = re.compile(
    r"^https://[^/]+/.+?/-/blob/([^/]+)/(.+?)(?:#L(\d+)(?:-L?(\d+))?)?$"
)
VSCODE_FILE_RE = re.compile(r"^vscode://file(/[^:#]+?)(?::(\d+)(?::\d+)?)?$")
FILE_URI_RE = re.compile(r"^file://(/[^#]+?)(?:#L(\d+)(?:-L(\d+))?)?$")


@dataclass(frozen=True)
class SymbolSpan:
    """Line span (1-indexed inclusive) for a Python symbol."""

    start: int
    end: int


class PythonSymbolIndex:
    """AST-backed symbol line index for Python source files."""

    def __init__(self) -> None:
        self._cache: dict[Path, tuple[dict[str, SymbolSpan], dict[str, list[SymbolSpan]], int]] = {}

    def _index_file(
        self, path: Path
    ) -> tuple[dict[str, SymbolSpan], dict[str, list[SymbolSpan]], int]:
        if path in self._cache:
            return self._cache[path]

        source = path.read_text(encoding="utf-8")
        line_count = len(source.splitlines())
        tree = ast.parse(source, filename=str(path))

        exact: dict[str, SymbolSpan] = {}
        methods_by_name: dict[str, list[SymbolSpan]] = {}

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end = node.end_lineno or node.lineno
                exact[node.name] = SymbolSpan(node.lineno, end)
            elif isinstance(node, ast.ClassDef):
                end = node.end_lineno or node.lineno
                exact[node.name] = SymbolSpan(node.lineno, end)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_end = item.end_lineno or item.lineno
                        span = SymbolSpan(item.lineno, m_end)
                        exact[f"{node.name}.{item.name}"] = span
                        methods_by_name.setdefault(item.name, []).append(span)

        self._cache[path] = (exact, methods_by_name, line_count)
        return self._cache[path]

    def line_count(self, path: Path) -> int:
        """Return total number of lines in ``path``."""
        if path.suffix == ".py":
            _, _, count = self._index_file(path)
            return count
        return len(path.read_text(encoding="utf-8", errors="ignore").splitlines())

    def resolve(self, path: Path, label: str) -> tuple[Optional[SymbolSpan], Optional[str]]:
        """Resolve a Markdown link label to a ``SymbolSpan`` in ``path``.

        Returns ``(span, warning_reason)``. For file-path labels, returns
        ``(None, None)``.
        """
        cleaned = label.strip().strip("`").strip()
        if not cleaned or _looks_like_file_path(cleaned, path):
            return None, None

        if path.suffix != ".py":
            return None, None

        exact, methods_by_name, _ = self._index_file(path)
        candidate = re.sub(r"\([^)]*\)$", "", cleaned).strip()

        if candidate in exact:
            return exact[candidate], None

        # Handle receiver-prefixed method references like `model.encode_documents()`
        if "." in candidate:
            tail = candidate.split(".")[-1]
            if tail in exact:
                return exact[tail], None
            matches = methods_by_name.get(tail, [])
            if len(matches) == 1:
                return matches[0], None
            if len(matches) > 1:
                return None, f"ambiguous method '{tail}' ({len(matches)} definitions)"

        matches = methods_by_name.get(candidate, [])
        if len(matches) == 1:
            return matches[0], None
        if len(matches) > 1:
            return None, f"ambiguous method '{candidate}' ({len(matches)} definitions)"

        return None, f"symbol '{candidate}' not found in {path.name}"


def _looks_like_file_path(label: str, target_path: Path) -> bool:
    if label == target_path.name or "/" in label:
        return True
    return target_path.suffix != "" and label.endswith(target_path.suffix)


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


def detect_github_repo(repo_root: Path) -> Optional[str]:
    """Parse ``owner/repo`` from ``git remote get-url origin`` if GitHub."""
    try:
        url = subprocess.check_output(
            ["git", "-C", str(repo_root), "remote", "get-url", "origin"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        return None

    m = re.match(r"^(?:git@github\.com:|https://github\.com/)([^/]+/[^/]+?)(?:\.git)?$", url)
    return m.group(1) if m else None


def detect_gitlab_url(repo_root: Path, remote: str = "internal") -> Optional[str]:
    """Parse ``https://<host>/<path>`` from ``git remote get-url <remote>``."""
    try:
        url = subprocess.check_output(
            ["git", "-C", str(repo_root), "remote", "get-url", remote],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        return None

    m = re.match(r"^git@([^:]+):(.+?)(?:\.git)?$", url)
    if m:
        return f"https://{m.group(1)}/{m.group(2)}"
    m = re.match(r"^(https?://[^/]+/.+?)(?:\.git)?$", url)
    return m.group(1) if m else None


def extract_frontmatter_branch(text: str) -> Optional[str]:
    """Read ``branch:`` from YAML frontmatter if present and non-empty."""
    m = FRONTMATTER_RE.match(text)
    if not m:
        return None
    try:
        data = yaml.safe_load(m.group(1))
    except yaml.YAMLError as exc:
        logger.warning("Failed to parse YAML frontmatter: %s", exc)
        return None
    if not isinstance(data, dict):
        return None
    branch = data.get("branch")
    if isinstance(branch, str) and branch.strip():
        return branch.strip()
    return None


@dataclass(frozen=True)
class ParsedLink:
    """Parsed code link pointing to a repository-relative path."""

    relpath: str
    start_line: Optional[int]
    end_line: Optional[int]
    url_branch: Optional[str]


def parse_code_link(url: str, main_root: Path) -> Optional[ParsedLink]:
    """Parse ``vscode://file/``, ``file:///``, or GitHub blob URLs inside ``main_root``."""
    abs_path: Optional[Path] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    url_branch: Optional[str] = None

    if m := VSCODE_FILE_RE.match(url):
        abs_path = Path(m.group(1))
        start_line = int(m.group(2)) if m.group(2) else None
    elif m := FILE_URI_RE.match(url):
        abs_path = Path(m.group(1))
        start_line = int(m.group(2)) if m.group(2) else None
        end_line = int(m.group(3)) if m.group(3) else None
    elif m := GITHUB_BLOB_RE.match(url):
        url_branch = m.group(2)
        rel = m.group(3)
        start_line = int(m.group(4)) if m.group(4) else None
        end_line = int(m.group(5)) if m.group(5) else None
        return ParsedLink(rel, start_line, end_line, url_branch)
    elif m := GITLAB_BLOB_RE.match(url):
        url_branch = m.group(1)
        rel = m.group(2)
        start_line = int(m.group(3)) if m.group(3) else None
        end_line = int(m.group(4)) if m.group(4) else None
        return ParsedLink(rel, start_line, end_line, url_branch)
    else:
        return None

    try:
        rel_obj = abs_path.relative_to(main_root)
    except ValueError:
        return None

    parts = rel_obj.parts
    if len(parts) >= 3 and parts[0] == ".worktrees":
        url_branch = parts[1]
        relpath = Path(*parts[2:]).as_posix()
    else:
        relpath = rel_obj.as_posix()

    return ParsedLink(relpath, start_line, end_line, url_branch)


def resolve_target_file(
    relpath: str,
    main_root: Path,
    branch: Optional[str],
    url_branch: Optional[str],
) -> tuple[Optional[Path], Optional[str]]:
    """Resolve the concrete file on disk using branch/worktree precedence.

    Returns ``(resolved_path, active_branch)``.
    """
    if branch and branch not in {"main", "master"}:
        wt_path = main_root / ".worktrees" / branch / relpath
        if wt_path.exists():
            return wt_path, branch

    main_path = main_root / relpath
    if main_path.exists():
        return main_path, branch if (branch and branch not in {"main", "master"}) else None

    if url_branch and url_branch not in {"main", "master"}:
        orig_wt_path = main_root / ".worktrees" / url_branch / relpath
        if orig_wt_path.exists():
            return orig_wt_path, url_branch

    return None, None


def format_link(
    target: TargetFormat,
    disk_path: Path,
    relpath: str,
    start_line: Optional[int],
    end_line: Optional[int],
    github_repo: Optional[str],
    github_ref: str,
    gitlab_url: Optional[str] = None,
) -> str:
    """Format a resolved link into ``vscode``, ``file``, ``github``, or ``gitlab`` URL."""
    if target == "vscode":
        base = f"vscode://file{disk_path.as_posix()}"
        return f"{base}:{start_line}" if start_line is not None else base

    if target == "file":
        base = f"file://{disk_path.as_posix()}"
        if start_line is None:
            return base
        if end_line is not None and end_line != start_line:
            return f"{base}#L{start_line}-L{end_line}"
        return f"{base}#L{start_line}"

    if target == "gitlab":
        if not gitlab_url:
            raise ValueError("GitLab target requested, but --gitlab-url could not be determined.")
        base = f"{gitlab_url.rstrip('/')}/-/blob/{github_ref}/{relpath}"
    else:
        if not github_repo:
            raise ValueError("GitHub target requested, but --github-repo could not be determined.")
        base = f"https://github.com/{github_repo}/blob/{github_ref}/{relpath}"

    if start_line is None:
        return base
    if end_line is not None and end_line != start_line:
        return f"{base}#L{start_line}-L{end_line}"
    return f"{base}#L{start_line}"


def process_markdown_file(
    md_path: Path,
    main_root: Path,
    index: PythonSymbolIndex,
    target: TargetFormat,
    branch_override: Optional[str],
    github_repo: Optional[str],
    ref_override: Optional[str],
    gitlab_url: Optional[str] = None,
) -> tuple[str, str, int]:
    """Process one Markdown file and return ``(original, updated, warning_count)``."""
    original = md_path.read_text(encoding="utf-8")
    effective_branch = branch_override or extract_frontmatter_branch(original)
    warnings = 0

    lines = original.splitlines(keepends=True)
    updated_lines: list[str] = []

    for line_no, line in enumerate(lines, start=1):

        def _replace(match: re.Match[str]) -> str:
            nonlocal warnings
            label, url = match.group(1), match.group(2)
            parsed = parse_code_link(url, main_root)
            if parsed is None:
                return match.group(0)

            disk_path, active_branch = resolve_target_file(
                parsed.relpath, main_root, effective_branch, parsed.url_branch
            )
            if disk_path is None:
                logger.warning("%s:%d: target file not found: %s", md_path, line_no, parsed.relpath)
                warnings += 1
                return match.group(0)

            span, warn = index.resolve(disk_path, label)
            if warn is not None:
                logger.warning("%s:%d: %s (keeping existing link)", md_path, line_no, warn)
                warnings += 1
                start_line, end_line = parsed.start_line, parsed.end_line
            elif span is not None:
                start_line, end_line = span.start, span.end
            else:
                # File-path link: preserve explicit line range only if still in bounds
                start_line, end_line = parsed.start_line, parsed.end_line
                if start_line is not None:
                    total = index.line_count(disk_path)
                    if start_line > total:
                        logger.warning(
                            "%s:%d: line %d exceeds %s length (%d)",
                            md_path,
                            line_no,
                            start_line,
                            parsed.relpath,
                            total,
                        )
                        warnings += 1

            github_ref = ref_override or active_branch or "main"
            new_url = format_link(
                target=target,
                disk_path=disk_path,
                relpath=parsed.relpath,
                start_line=start_line,
                end_line=end_line,
                github_repo=github_repo,
                github_ref=github_ref,
                gitlab_url=gitlab_url,
            )
            return f"[{label}]({new_url})"

        updated_lines.append(LINK_RE.sub(_replace, line))

    return original, "".join(updated_lines), warnings


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for updating wiki code links."""
    parser = argparse.ArgumentParser(description="Update and convert code links in Markdown wiki.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(".gemini/wiki"),
        help="Root directory of Markdown files to update (default: .gemini/wiki)",
    )
    parser.add_argument(
        "--target",
        choices=["vscode", "file", "github", "gitlab"],
        default="vscode",
        help="Output link format (default: vscode)",
    )
    parser.add_argument("--branch", default=None, help="Override branch/worktree for all files")
    parser.add_argument("--ref", default=None, help="GitHub/GitLab ref override (branch, tag, or SHA)")
    parser.add_argument("--github-repo", default=None, help="GitHub owner/repo override")
    parser.add_argument("--gitlab-url", default=None, help="GitLab base URL override (e.g. https://git.isir.upmc.fr/org/repo)")
    parser.add_argument("--repo-root", type=Path, default=None, help="Main repository root path")
    parser.add_argument("--dry-run", action="store_true", help="Print diffs without modifying files")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any links are stale or produce warnings",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    main_root = (args.repo_root or detect_main_repo_root(Path.cwd())).resolve()
    github_repo = args.github_repo or detect_github_repo(main_root)
    gitlab_url = args.gitlab_url or detect_gitlab_url(main_root)

    if not args.root.exists():
        logger.error("Root directory does not exist: %s", args.root)
        return 2

    md_files = sorted(
        p
        for p in args.root.rglob("*.md")
        if ".obsidian" not in p.parts
    )
    if not md_files:
        logger.warning("No Markdown files found under %s", args.root)
        return 0

    index = PythonSymbolIndex()
    changed_files = 0
    total_warnings = 0

    for md_path in md_files:
        original, updated, warnings = process_markdown_file(
            md_path=md_path,
            main_root=main_root,
            index=index,
            target=args.target,
            branch_override=args.branch,
            github_repo=github_repo,
            ref_override=args.ref,
            gitlab_url=gitlab_url,
        )
        total_warnings += warnings

        if updated != original:
            changed_files += 1
            if args.dry_run or args.check:
                diff = difflib.unified_diff(
                    original.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=str(md_path),
                    tofile=str(md_path),
                )
                sys.stdout.writelines(diff)
            else:
                md_path.write_text(updated, encoding="utf-8")
                logger.info("Updated %s", md_path)

    logger.info(
        "Processed %d files (%d changed, %d warnings)",
        len(md_files),
        changed_files,
        total_warnings,
    )
    if args.check and (changed_files > 0 or total_warnings > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
