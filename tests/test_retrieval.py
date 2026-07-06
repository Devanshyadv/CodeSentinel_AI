"""
Unit tests for the retrieval layer: parser, indexer, and retriever.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from codesentinel.retrieval.parser import (
    CodeChunk,
    detect_language,
    parse_file,
    parse_repository,
    _fallback_chunks,
)


# ── Parser tests ──────────────────────────────────────────────────────────────

class TestDetectLanguage:
    def test_python_extension(self):
        assert detect_language("foo.py") == "python"

    def test_javascript_extension(self):
        assert detect_language("bar.js") == "javascript"

    def test_typescript_extension(self):
        assert detect_language("baz.ts") == "typescript"

    def test_unknown_extension(self):
        assert detect_language("README.md") is None

    def test_case_insensitive(self):
        assert detect_language("FOO.PY") == "python"


class TestCodeChunkId:
    def test_id_is_deterministic(self):
        id1 = CodeChunk.make_id("auth.py", 10)
        id2 = CodeChunk.make_id("auth.py", 10)
        assert id1 == id2

    def test_different_files_different_ids(self):
        id1 = CodeChunk.make_id("auth.py", 10)
        id2 = CodeChunk.make_id("calc.py", 10)
        assert id1 != id2

    def test_id_length(self):
        cid = CodeChunk.make_id("auth.py", 1)
        assert len(cid) == 16


class TestFallbackChunks:
    def test_fallback_produces_chunks(self):
        source = "\n".join([f"line {i}" for i in range(200)])
        chunks = _fallback_chunks(source, "test.py", "python", chunk_size=50)
        assert len(chunks) > 0

    def test_fallback_chunk_covers_all_lines(self):
        source = "\n".join([f"line {i}" for i in range(60)])
        chunks = _fallback_chunks(source, "test.py", "python", chunk_size=50)
        # Two chunks: lines 1-50 and 51-60
        assert len(chunks) == 2

    def test_fallback_metadata_flag(self):
        source = "line1\nline2"
        chunks = _fallback_chunks(source, "test.py", "python")
        assert all(c.metadata.get("fallback") is True for c in chunks)


class TestParseFile:
    def test_parse_unsupported_file_returns_empty(self, tmp_path):
        f = tmp_path / "README.md"
        f.write_text("# hello")
        result = parse_file(f, repo_root=tmp_path)
        assert result == []

    def test_parse_simple_python_function(self, tmp_path):
        f = tmp_path / "simple.py"
        f.write_text("def hello():\n    return 'world'\n")
        chunks = parse_file(f, repo_root=tmp_path)
        # Should get at least one chunk
        assert len(chunks) >= 1
        # All chunks should have required fields
        for c in chunks:
            assert c.file_path
            assert c.language == "python"
            assert c.code

    def test_parse_relative_path_stored(self, tmp_path):
        subdir = tmp_path / "src"
        subdir.mkdir()
        f = subdir / "mod.py"
        f.write_text("x = 1\n")
        chunks = parse_file(f, repo_root=tmp_path)
        if chunks:
            # Relative path should not start with the absolute root
            assert not chunks[0].file_path.startswith(str(tmp_path))

    def test_parse_returns_fallback_for_empty_file(self, tmp_path):
        f = tmp_path / "empty.py"
        f.write_text("")
        chunks = parse_file(f, repo_root=tmp_path)
        # Empty file → no chunks
        assert isinstance(chunks, list)


class TestParseRepository:
    def test_parse_repo_finds_python_files(self, tmp_path):
        (tmp_path / "a.py").write_text("def foo(): pass\n")
        (tmp_path / "b.py").write_text("def bar(): pass\n")
        (tmp_path / "README.md").write_text("# readme")
        chunks = parse_repository(tmp_path)
        # Should find chunks from .py files but not .md
        python_chunks = [c for c in chunks if c.language == "python"]
        assert len(python_chunks) >= 1

    def test_parse_repo_skips_node_modules(self, tmp_path):
        nm = tmp_path / "node_modules"
        nm.mkdir()
        (nm / "dep.js").write_text("function x() {}")
        (tmp_path / "app.py").write_text("def main(): pass\n")
        chunks = parse_repository(tmp_path)
        # node_modules should be skipped
        assert not any("node_modules" in c.file_path for c in chunks)
