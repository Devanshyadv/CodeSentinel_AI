"""
GitHub integration tool for CodeSentinel.

Handles repository cloning, file tree enumeration, content fetching,
and metadata retrieval. Never logs or exposes the GitHub token.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from codesentinel.config import settings

# Language detection by extension
EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".go": "Go",
    ".rb": "Ruby",
    ".rs": "Rust",
    ".cpp": "C++",
    ".c": "C",
    ".cs": "C#",
    ".php": "PHP",
    ".swift": "Swift",
    ".kt": "Kotlin",
}

SUPPORTED_LANGUAGES = {"Python", "JavaScript", "TypeScript", "Java", "Go"}

SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", "venv", ".venv", "env",
    "dist", "build", ".mypy_cache", ".pytest_cache", "migrations",
    ".next", "coverage", ".tox",
}

SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".pdf",
    ".zip", ".tar", ".gz", ".exe", ".dll", ".so", ".dylib",
    ".woff", ".woff2", ".ttf", ".eot",
    ".lock",  # package-lock.json, yarn.lock etc.
    ".pyc", ".pyo",
}


class GitHubTool:
    """
    Provides repository cloning and inspection capabilities.

    All methods that communicate with GitHub use the token from settings
    but never log it.
    """

    def __init__(self) -> None:
        self._github = None  # lazy initialised

    def _get_github(self):
        """Lazily initialise PyGithub client."""
        if self._github is None:
            from github import Github  # noqa: PLC0415
            if settings.GITHUB_TOKEN:
                self._github = Github(settings.GITHUB_TOKEN)
            else:
                logger.warning("GITHUB_TOKEN not set — using unauthenticated GitHub API (rate-limited).")
                self._github = Github()
        return self._github

    # ── URL helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _normalise_url(url: str) -> str:
        """Convert SSH GitHub URLs to HTTPS for cloning."""
        # git@github.com:user/repo.git → https://github.com/user/repo.git
        ssh_pattern = re.compile(r"git@github\.com:(.+?)(?:\.git)?$")
        m = ssh_pattern.match(url.strip())
        if m:
            return f"https://github.com/{m.group(1)}.git"
        return url.strip()

    @staticmethod
    def _extract_repo_full_name(url: str) -> str:
        """Extract 'owner/repo' from a GitHub URL."""
        url = GitHubTool._normalise_url(url)
        # https://github.com/owner/repo(.git)?
        m = re.search(r"github\.com[/:](.+?)(?:\.git)?$", url)
        if m:
            return m.group(1).rstrip("/")
        raise ValueError(f"Cannot extract repo full name from URL: {url}")

    # ── Clone ─────────────────────────────────────────────────────────────────

    def clone_repo(self, url: str, target_dir: Optional[Path] = None) -> Path:
        """
        Clone *url* to a local directory under settings.REPO_CLONE_DIR.

        If the directory already exists, performs a git pull instead of
        a fresh clone to avoid redundant downloads.

        Args:
            url: HTTPS or SSH GitHub repository URL.
            target_dir: Override destination path (optional).

        Returns:
            Absolute Path to the cloned repository root.
        """
        import git  # gitpython  # noqa: PLC0415

        clone_url = self._normalise_url(url)

        if target_dir is None:
            repo_name = clone_url.rstrip("/").rstrip(".git").split("/")[-1]
            target_dir = Path(settings.REPO_CLONE_DIR) / repo_name

        target_dir = target_dir.resolve()

        if target_dir.exists() and (target_dir / ".git").exists():
            logger.info(f"Repository already cloned at {target_dir} — pulling latest changes.")
            repo = git.Repo(target_dir)
            try:
                repo.remotes.origin.pull()
            except Exception as exc:
                logger.warning(f"git pull failed (using cached): {exc}")
            return target_dir

        target_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Cloning {clone_url} → {target_dir}")

        # Inject token into URL for private repos (never logged)
        if settings.GITHUB_TOKEN and clone_url.startswith("https://github.com/"):
            auth_url = clone_url.replace(
                "https://github.com/",
                f"https://{settings.GITHUB_TOKEN}@github.com/",
            )
        else:
            auth_url = clone_url

        git.Repo.clone_from(auth_url, target_dir, depth=1)
        logger.info(f"Clone complete: {target_dir}")
        return target_dir

    # ── File tree ─────────────────────────────────────────────────────────────

    def get_file_tree(self, local_path: str | Path) -> list[dict[str, Any]]:
        """
        Walk the cloned repository and return metadata for each source file.

        Skips binary files, hidden directories, dependency folders, and
        unsupported file types.

        Returns:
            List of dicts: {path, language, size, ast_nodes, complexity_score}.
            ast_nodes and complexity_score are set to 0 here; the planner
            agent fills them in from the parsed chunks.
        """
        root = Path(local_path)
        tree: list[dict[str, Any]] = []

        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file():
                continue

            # Skip hidden / dependency / build directories
            parts = file_path.relative_to(root).parts
            if any(part.startswith(".") and part != "." for part in parts[:-1]):
                continue
            if any(part in SKIP_DIRS for part in parts):
                continue

            # Skip unwanted extensions
            suffix = file_path.suffix.lower()
            if suffix in SKIP_EXTENSIONS:
                continue

            language = EXTENSION_LANGUAGE_MAP.get(suffix)
            if language not in SUPPORTED_LANGUAGES:
                continue

            try:
                size = file_path.stat().st_size
                if size == 0 or size > 1_000_000:  # skip empty or >1 MB
                    continue
            except OSError:
                continue

            rel_path = str(file_path.relative_to(root)).replace("\\", "/")

            # Skip obvious non-source files
            name = file_path.name
            if name in ("__init__.py",) and size < 100:
                continue  # tiny inits add noise

            tree.append({
                "path": rel_path,
                "language": language,
                "size": size,
                "ast_nodes": 0,       # filled by planner
                "complexity_score": 0.0,  # filled by planner
            })

        logger.info(f"File tree: {len(tree)} source files found in {local_path}")
        return tree

    # ── File content ──────────────────────────────────────────────────────────

    def get_file_content(self, local_path: str | Path, file_path: str) -> str:
        """
        Read and return the text content of *file_path* relative to *local_path*.

        Returns empty string if the file cannot be read.
        """
        full_path = Path(local_path) / file_path
        try:
            return full_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning(f"Cannot read {full_path}: {exc}")
            return ""

    # ── Repo metadata ─────────────────────────────────────────────────────────

    def get_repo_metadata(self, url: str) -> dict[str, Any]:
        """
        Fetch repository metadata from the GitHub API.

        Returns a dict with: name, description, stars, language, topics,
        default_branch, url.  Falls back to minimal metadata when the
        API is unavailable or the token is missing.
        """
        try:
            gh = self._get_github()
            full_name = self._extract_repo_full_name(url)
            repo = gh.get_repo(full_name)
            metadata = {
                "name": repo.full_name,
                "description": repo.description or "",
                "stars": repo.stargazers_count,
                "language": repo.language or "Unknown",
                "topics": repo.get_topics(),
                "default_branch": repo.default_branch,
                "url": repo.html_url,
                "size_kb": repo.size,
                "open_issues": repo.open_issues_count,
            }
            logger.info(f"Fetched metadata for {full_name} ({metadata['stars']} stars)")
            return metadata
        except Exception as exc:
            logger.warning(f"Could not fetch repo metadata (continuing): {exc}")
            # Return minimal metadata derived from URL
            try:
                full_name = self._extract_repo_full_name(url)
            except ValueError:
                full_name = "unknown/unknown"
            return {
                "name": full_name,
                "description": "",
                "stars": 0,
                "language": "Unknown",
                "topics": [],
                "default_branch": "main",
                "url": url,
                "size_kb": 0,
                "open_issues": 0,
            }

    # ── Convenience: full repo info ───────────────────────────────────────────

    def prepare_repository(self, url: str) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
        """
        Clone repo, fetch metadata, and build file tree in one call.

        Returns:
            (local_path, metadata, file_tree)
        """
        local_path = self.clone_repo(url)
        metadata = self.get_repo_metadata(url)
        file_tree = self.get_file_tree(local_path)
        return local_path, metadata, file_tree
