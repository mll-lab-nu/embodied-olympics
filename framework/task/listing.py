"""The one lister of a Tasks directory (tasks/, build/tasks/): which entries are Tasks.

A Task is a directory whose name starts with neither "." (a dot-entry: a writer's leftover, a lock, an editor's file)
nor holds "__" (a variant a tool writes beside the Tasks, tasks/<id>__<v>/, gitignored: the champion Task), unless
variants=True. `need` names a file the directory must hold (e.g. "taskspec.json"). Standard library only."""
from __future__ import annotations

from pathlib import Path


def is_task_name(name: str, variants: bool = False) -> bool:
    return bool(name) and not name.startswith(".") and (variants or "__" not in name)


def task_dirs(root, need: str | None = None, variants: bool = False, pattern: str = "*") -> list[Path]:
    """The Task directories directly under ROOT matching PATTERN, sorted by name."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p for p in root.glob(pattern) if p.is_dir() and is_task_name(p.name, variants)
                  and (need is None or (p / need).is_file()))
