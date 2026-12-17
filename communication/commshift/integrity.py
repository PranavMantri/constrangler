"""Validate the public inputs against their recorded bytes before analysis."""

from hashlib import sha256
from pathlib import Path

from .common import ROOT, require


def check_inputs(root: Path = ROOT) -> int:
    manifest = (root / "data" / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    names = set()
    for line in manifest:
        expected, name = line.split("  ", 1)
        path = root / name
        require(name not in names and path.is_file(), f"Missing or duplicated input {name}")
        require(path.resolve().is_relative_to(root.resolve()), "Invalid input path")
        actual = sha256(path.read_bytes()).hexdigest()
        require(
            actual == expected,
            f"Changed input {name}. Check the release or use --skip-checksums on your own copy.",
        )
        names.add(name)
    return len(names)
