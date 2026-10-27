"""The Task (fw_pattern_1020.md 3.0 ①, 3.2, 3.8): what a Task is made of, how it is frozen and how its identity is
checked. Standard library only (Python >= 3.11).

A Task directory (tasks/<id>/; the generator tools/generate.py writes it):
    taskspec.json        TaskSpec v1 (eo-taskspec/1)                      spec.py
    instruction.md       the agent's instruction (9 sections)              instruction.py, rules.py
    manifest.json        the source manifest (eo-task-manifest/1)          lock.py
    manifest.lock.json   the lock file (eo-task-lock/1)                     lock.py, images.py
    release.json         the candidate release (eo-task-release/1)          release.py
    + the Harbor package the backend runs (task.toml, environment/, tests/ with tests/task/, solution/)

Identity: release = H(taskspec, instruction, lock) (release.py); task_key is the readable name.
Checks: verify.verify_package (the Runner, at the start of a match), verify.task_identity (the Judge), images
(the official image on this host), secretset (no secret file in a seat or a practice sidecar), equivalence (the
golden replays of two releases), release.freeze (the registry of frozen releases, never overwritten).
Undecided items and undeclared sport facts: defaults.toml (defaults.py), the one configurable point; the plugin
facts the sports do not declare yet: facts.py, plugin_facts/.
"""
