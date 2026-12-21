"""Restore the execution paths used by the original scripts and reports."""
from pathlib import Path
from hashlib import sha256
import json
import posixpath
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Run"


def inside(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or path == folder:
        raise ValueError(name)
    return path


def restore_links(text, source, target, mapping):
    def rewrite(match):
        url = match[1]
        key = posixpath.normpath(posixpath.join(posixpath.dirname(source), url))
        if key not in mapping:
            return match[0]
        return "](" + posixpath.relpath(mapping[key], posixpath.dirname(target) or ".") + ")"

    return re.sub(r"\]\(([^)]+)\)", rewrite, text)


def main():
    if OUT.exists() or OUT.is_symlink():
        raise SystemExit("Run already exists. Use Run/README.md or prepare in a fresh copy.")
    layout = json.loads((ROOT / "Shared/layout.json").read_text(encoding="utf8"))
    reverse = {source: name for name, (source, _) in layout.items()}
    verified = {}
    for name, (source, digest) in layout.items():
        raw = inside(ROOT, source).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raw = raw.replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Changed input: " + source)
        if name.endswith(".md"):
            raw = restore_links(raw.decode("utf8"), source, name, reverse).encode("utf8")
        verified[inside(OUT, name)] = raw
    OUT.mkdir()
    for path, raw in verified.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    print("Ready. Open Run/README.md for the original commands.")


if __name__ == "__main__":
    main()
