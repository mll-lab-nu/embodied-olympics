"""Run the spec draft's own checker (fwspec/check_examples.py) on a directory of exported records: every record
against its schema, plus the cross-record rules (digest chain, slots, fixtures, runs, verdicts, ledgers, persistent
lines, seasons). The checker was written for the draft's examples, whose digests are cut to 8 hex characters; real
records carry all 64, so it runs here with its digest length set to 64. Needs PyYAML and jsonschema.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import warnings
from pathlib import Path

from . import records as records_mod


def run(directory: Path | str, *, spec: Path | str | None = None, digest_len: int = 64) -> dict:
    """{"errors": [...], "warnings": [...], "findings": [...], "output": str} of the checker over `directory`."""
    spec_dir = Path(spec) if spec else records_mod.spec_dir()
    path = spec_dir / "check_examples.py"
    if not path.is_file():
        raise FileNotFoundError(f"no check_examples.py in {spec_dir}")
    mod_spec = importlib.util.spec_from_file_location(f"_eo_check_examples_{id(directory)}", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)          # a fresh module: the checker keeps its findings in module globals
    mod.HERE = str(spec_dir)
    mod.EX = str(Path(directory))
    mod.DIGEST_LEN = digest_len
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)      # the checker opens its files without closing them
        warnings.simplefilter("ignore", DeprecationWarning)   # jsonschema.RefResolver
        rc = mod.main()
    return {"rc": rc, "errors": list(mod.ERRORS), "warnings": list(mod.WARNINGS),
            "findings": list(getattr(mod, "FINDINGS", [])), "output": buf.getvalue()}
