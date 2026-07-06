"""
AST-based code parser for CodeSentinel.

Uses tree-sitter to extract semantic chunks (functions, classes, imports)
from Python and JavaScript/TypeScript source files.  Falls back to
line-based splitting when tree-sitter cannot parse a file.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

# tree-sitter >= 0.23 ships language bindings as separate packages.
try:
    import tree_sitter_python as tspython
    import tree_sitter_javascript as tsjavascript
    from tree_sitter import Language, Parser, Node
    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False
    logger.warning("tree-sitter not available; falling back to line-based parsing.")


# -- Data model ----------------------------------------------------------------

@dataclass
class CodeChunk:
    """A self-contained semantic unit extracted from a source file."""

    chunk_id: str
    """SHA-1 of file_path + start_line for stable identity."""

    file_path: str
    """Relative path from the repository root."""

    language: str
    """'python', 'javascript', or 'typescript'."""

    chunk_type: str
    """One of: 'function', 'class', 'import', 'global', 'fallback'."""

    name: str
    """Identifier name (function/class name, or '' for imports/globals)."""

    code: str
    """Full source text of this chunk."""

    start_line: int
    """1-based line number where this chunk starts."""

    end_line: int
    """1-based line number where this chunk ends."""

    metadata: dict = field(default_factory=dict)
    """Extra information: docstring, parameters, decorators, etc."""

    @classmethod
    def make_id(cls, file_path: str, start_line: int) -> str:
        key = f"{file_path}:{start_line}"
        return hashlib.sha1(key.encode()).hexdigest()[:16]


# -- Language helpers ----------------------------------------------------------

def _build_parsers() -> dict[str, "Parser"]:
    """Instantiate one tree-sitter Parser per supported language."""
    if not TREE_SITTER_AVAILABLE:
        return {}
    parsers: dict[str, Parser] = {}
    try:
        py_lang = Language(tspython.language())
        p = Parser(py_lang)
        parsers["python"] = p
    except Exception as exc:
        logger.debug(f"Python parser init failed: {exc}")
    try:
        js_lang = Language(tsjavascript.language())
        p = Parser(js_lang)
        parsers["javascript"] = p
        parsers["typescript"] = p  # reuse JS grammar for TS (good enough for chunking)
    except Exception as exc:
        logger.debug(f"JavaScript parser init failed: {exc}")
    return parsers


_PARSERS: dict[str, "Parser"] = {}  # lazily populated on first use


def _get_parser(language: str) -> Optional["Parser"]:
    global _PARSERS
    if not _PARSERS:
        _PARSERS = _build_parsers()
    return _PARSERS.get(language)


EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
}


def detect_language(file_path: str | Path) -> Optional[str]:
    """Return the language key for *file_path*, or None if unsupported."""
    return EXTENSION_TO_LANGUAGE.get(Path(file_path).suffix.lower())


# -- Node traversal helpers ----------------------------------------------------

def _node_text(node: "Node", source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _first_child_of_type(node: "Node", *types: str) -> Optional["Node"]:
    for child in node.children:
        if child.type in types:
            return child
    return None


def _get_docstring(node: "Node", source: bytes) -> str:
    """Extract the first string literal from a function/class body as docstring."""
    body = _first_child_of_type(node, "block", "statement_block")
    if body is None:
        return ""
    for child in body.children:
        if child.type == "expression_statement":
            inner = _first_child_of_type(child, "string")
            if inner:
                raw = _node_text(inner, source)
                return raw.strip("'\"").strip()
    return ""


def _extract_params(node: "Node", source: bytes) -> list[str]:
    """Return parameter names from a function_definition parameters node."""
    params_node = _first_child_of_type(node, "parameters", "formal_parameters")
    if params_node is None:
        return []
    params = []
    for child in params_node.children:
        if child.type in ("identifier", "typed_parameter", "default_parameter",
                          "typed_default_parameter"):
            name_node = child if child.type == "identifier" else _first_child_of_type(child, "identifier")
            if name_node:
                params.append(_node_text(name_node, source))
    return params


# -- Python extraction ---------------------------------------------------------

def _extract_python_chunks(source_bytes: bytes, file_path: str) -> list[CodeChunk]:
    parser = _get_parser("python")
    if parser is None:
        return []

    tree = parser.parse(source_bytes)
    chunks: list[CodeChunk] = []

    def visit(node: "Node") -> None:
        if node.type == "function_definition":
            name_node = _first_child_of_type(node, "identifier")
            name = _node_text(name_node, source_bytes) if name_node else "<anonymous>"
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            code = _node_text(node, source_bytes)
            docstring = _get_docstring(node, source_bytes)
            params = _extract_params(node, source_bytes)
            chunks.append(CodeChunk(
                chunk_id=CodeChunk.make_id(file_path, start),
                file_path=file_path,
                language="python",
                chunk_type="function",
                name=name,
                code=code,
                start_line=start,
                end_line=end,
                metadata={"docstring": docstring, "parameters": params},
            ))
            # Do NOT recurse into nested functions -- they are included in parent code
            return

        if node.type == "class_definition":
            name_node = _first_child_of_type(node, "identifier")
            name = _node_text(name_node, source_bytes) if name_node else "<anonymous>"
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            code = _node_text(node, source_bytes)
            chunks.append(CodeChunk(
                chunk_id=CodeChunk.make_id(file_path, start),
                file_path=file_path,
                language="python",
                chunk_type="class",
                name=name,
                code=code,
                start_line=start,
                end_line=end,
                metadata={},
            ))
            return  # class body handled by the class chunk itself

        if node.type in ("import_statement", "import_from_statement"):
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            code = _node_text(node, source_bytes)
            chunks.append(CodeChunk(
                chunk_id=CodeChunk.make_id(file_path, start),
                file_path=file_path,
                language="python",
                chunk_type="import",
                name="",
                code=code,
                start_line=start,
                end_line=end,
                metadata={},
            ))
            return

        for child in node.children:
            visit(child)

    visit(tree.root_node)
    return chunks


# -- JavaScript extraction -----------------------------------------------------

def _extract_js_chunks(source_bytes: bytes, file_path: str, language: str) -> list[CodeChunk]:
    parser = _get_parser("javascript")
    if parser is None:
        return []

    tree = parser.parse(source_bytes)
    chunks: list[CodeChunk] = []

    FUNC_TYPES = {
        "function_declaration",
        "arrow_function",
        "function_expression",
        "method_definition",
    }

    def visit(node: "Node") -> None:
        if node.type in FUNC_TYPES:
            name_node = _first_child_of_type(node, "identifier", "property_identifier")
            name = _node_text(name_node, source_bytes) if name_node else "<anonymous>"
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            code = _node_text(node, source_bytes)
            chunks.append(CodeChunk(
                chunk_id=CodeChunk.make_id(file_path, start),
                file_path=file_path,
                language=language,
                chunk_type="function",
                name=name,
                code=code,
                start_line=start,
                end_line=end,
                metadata={},
            ))
            return

        if node.type == "class_declaration":
            name_node = _first_child_of_type(node, "identifier")
            name = _node_text(name_node, source_bytes) if name_node else "<anonymous>"
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            code = _node_text(node, source_bytes)
            chunks.append(CodeChunk(
                chunk_id=CodeChunk.make_id(file_path, start),
                file_path=file_path,
                language=language,
                chunk_type="class",
                name=name,
                code=code,
                start_line=start,
                end_line=end,
                metadata={},
            ))
            return

        if node.type in ("import_statement", "import_declaration"):
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            code = _node_text(node, source_bytes)
            chunks.append(CodeChunk(
                chunk_id=CodeChunk.make_id(file_path, start),
                file_path=file_path,
                language=language,
                chunk_type="import",
                name="",
                code=code,
                start_line=start,
                end_line=end,
                metadata={},
            ))
            return

        for child in node.children:
            visit(child)

    visit(tree.root_node)
    return chunks


# -- Fallback line splitter ----------------------------------------------------

def _fallback_chunks(source: str, file_path: str, language: str,
                     chunk_size: int = 50) -> list[CodeChunk]:
    """Split *source* into fixed-size line windows when AST parsing fails."""
    lines = source.splitlines()
    chunks: list[CodeChunk] = []
    for i in range(0, len(lines), chunk_size):
        window = lines[i: i + chunk_size]
        start = i + 1
        end = i + len(window)
        code = "\n".join(window)
        chunks.append(CodeChunk(
            chunk_id=CodeChunk.make_id(file_path, start),
            file_path=file_path,
            language=language,
            chunk_type="fallback",
            name="",
            code=code,
            start_line=start,
            end_line=end,
            metadata={"fallback": True},
        ))
    return chunks


# -- Public API ----------------------------------------------------------------

def parse_file(file_path: str | Path, repo_root: str | Path = ".") -> list[CodeChunk]:
    """
    Parse a single source file and return its CodeChunks.

    Args:
        file_path: Absolute or repo-relative path to the source file.
        repo_root: Repository root used to compute relative paths stored in chunks.

    Returns:
        List of CodeChunks; empty list if file is binary or unsupported.
    """
    abs_path = Path(file_path)
    rel_path = str(abs_path.relative_to(repo_root)) if abs_path.is_absolute() else str(file_path)
    language = detect_language(abs_path)

    if language is None:
        return []

    try:
        source_bytes = abs_path.read_bytes()
        source_text = source_bytes.decode("utf-8", errors="replace")
    except OSError as exc:
        logger.warning(f"Cannot read {file_path}: {exc}")
        return []

    logger.debug(f"Parsing {rel_path} ({language})")

    if not TREE_SITTER_AVAILABLE:
        return _fallback_chunks(source_text, rel_path, language)

    try:
        if language == "python":
            chunks = _extract_python_chunks(source_bytes, rel_path)
        else:
            chunks = _extract_js_chunks(source_bytes, rel_path, language)

        if not chunks:
            # File parsed but no top-level constructs found; fall back
            chunks = _fallback_chunks(source_text, rel_path, language)

        logger.debug(f"  -> {len(chunks)} chunks extracted")
        return chunks

    except Exception as exc:
        logger.warning(f"tree-sitter failed on {rel_path}: {exc}. Using fallback.")
        return _fallback_chunks(source_text, rel_path, language)


def parse_repository(repo_path: str | Path, file_list: Optional[list[str]] = None) -> list[CodeChunk]:
    """
    Walk *repo_path* and parse every supported source file.

    Args:
        repo_path: Root of the cloned repository.
        file_list: If given, parse only these relative paths.

    Returns:
        Combined list of CodeChunks from all parsed files.
    """
    root = Path(repo_path)
    all_chunks: list[CodeChunk] = []

    SKIP_DIRS = {
        "node_modules", ".git", "__pycache__", "venv", ".venv",
        "env", "dist", "build", ".mypy_cache", ".pytest_cache",
    }

    if file_list:
        paths = [root / p for p in file_list]
    else:
        paths = [
            p for p in root.rglob("*")
            if p.is_file()
            and not any(part in SKIP_DIRS for part in p.parts)
            and detect_language(p) is not None
        ]

    logger.info(f"Parsing {len(paths)} files in {repo_path}")
    for path in paths:
        chunks = parse_file(path, repo_root=root)
        all_chunks.extend(chunks)

    logger.info(f"Total chunks extracted: {len(all_chunks)}")
    return all_chunks
