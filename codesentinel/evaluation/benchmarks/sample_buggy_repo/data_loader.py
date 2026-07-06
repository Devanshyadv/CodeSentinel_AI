"""
Data loader module with intentional bugs for CodeSentinel evaluation.

Bugs planted:
1. File handle not closed (resource leak) — open() without with statement
2. None not checked before attribute access — NoneType crash
3. Index not validated — potential IndexError on empty data
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional


def load_csv(file_path: str) -> list[dict[str, Any]]:
    """
    Load a CSV file and return its rows as a list of dicts.

    Bug: file handle is never closed — resource leak.
    The file object stays open for the lifetime of the process.
    """
    f = open(file_path, "r", encoding="utf-8")  # BUG: resource leak — no with statement
    reader = csv.DictReader(f)
    rows = list(reader)
    # f.close() is missing — garbage collector may eventually close it, but not guaranteed
    return rows


def get_first_record(file_path: str) -> dict[str, Any]:
    """
    Return the first record from a CSV file.

    Bug: does not handle empty file — rows[0] will raise IndexError.
    """
    rows = load_csv(file_path)
    return rows[0]  # BUG: IndexError if file is empty


def parse_config(config_path: str) -> dict[str, Any]:
    """
    Parse a JSON config file and return the configuration dict.

    Bug: return value is used without None check in callers.
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None  # BUG: returns None; callers do config["key"] → NoneType crash  # type: ignore


def get_config_value(config_path: str, key: str) -> Any:
    """
    Get a specific value from a JSON config file.

    Bug: config may be None (when file not found) — will crash on config[key].
    """
    config = parse_config(config_path)
    return config[key]  # BUG: NoneType is not subscriptable when config is None


def process_records(records: list[dict[str, Any]], transform_fn=None) -> list[dict[str, Any]]:
    """
    Apply transform_fn to each record and return transformed list.

    No intentional bug — control function.
    """
    if transform_fn is None:
        return records
    return [transform_fn(r) for r in records]
