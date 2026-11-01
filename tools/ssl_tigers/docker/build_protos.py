"""Compile the SSL .proto files (fetched at image build time, never stored in our repository) into one flat Python
package directory. Usage: python build_protos.py OUT_DIR PROTO_ROOT..."""

import pathlib
import shutil
import sys

from grpc_tools import protoc

out = pathlib.Path(sys.argv[1])
flat = out.parent / "flat"
flat.mkdir(parents=True, exist_ok=True)
seen = {}
for root in sys.argv[2:]:
    for p in sorted(pathlib.Path(root).rglob("*.proto")):
        seen.setdefault(p.name, p)  # first root wins (the game controller's copy of shared files)
for name, p in seen.items():
    shutil.copy(p, flat / name)
# imports in the upstream files use paths relative to their roots or bare names: flatten them
for f in flat.glob("*.proto"):
    lines = []
    for line in f.read_text().splitlines():
        s = line.strip()
        if s.startswith("import ") and '"' in s:
            target = s.split('"')[1]
            if not target.startswith("google/"):
                line = f'import "{pathlib.PurePosixPath(target).name}";'
        lines.append(line)
    f.write_text("\n".join(lines) + "\n")
files = sorted(str(f.name) for f in flat.glob("*.proto"))
inc = str(pathlib.Path(protoc.__file__).parent / "_proto")
rc = protoc.main(["protoc", f"-I{flat}", f"-I{inc}", f"--python_out={out}", *files])
if rc:
    sys.exit(rc)
print("compiled", len(files), "protos:", " ".join(files))
