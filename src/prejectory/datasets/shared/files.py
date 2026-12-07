"""Fast, sorted file listings for loaders with very many source files."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def sorted_files(directory: Path, suffix: str, *, in_subdirectories: bool = False) -> list[str]:
    """Return the paths of files ending in `suffix`, sorted as `sorted(Path(...))` sorts them.

    With `in_subdirectories`, files are taken from the directories directly
    below `directory` (like `directory.glob("*/*<suffix>")`); otherwise from
    `directory` itself (like `directory.glob("*<suffix>")`). A missing
    directory yields no files.

    `os.scandir` reads each directory once without building a `Path` per entry,
    and sorting the plain names of each level avoids comparing `Path` objects,
    which dominates for hundreds of thousands of files.
    """
    if not directory.is_dir():
        return []
    if not in_subdirectories:
        return _sorted_entries(str(directory), suffix)

    with os.scandir(directory) as entries:
        subdirectories = sorted((entry for entry in entries if entry.is_dir()), key=_sort_key)
    files: list[str] = []
    for subdirectory in subdirectories:
        files.extend(_sorted_entries(subdirectory.path, suffix))
    return files


def _sorted_entries(directory: str, suffix: str) -> list[str]:
    with os.scandir(directory) as entries:
        matches = [entry for entry in entries if entry.name.endswith(suffix)]
    return [entry.path for entry in sorted(matches, key=_sort_key)]


def _sort_key(entry: os.DirEntry[str]) -> str:
    # `Path` comparison is case-insensitive on Windows; `normcase` matches that.
    return os.path.normcase(entry.name)
