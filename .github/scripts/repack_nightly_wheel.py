"""Repackage a CI wheel for Nightly without rebuilding native code."""
import argparse
from copy import copy
import re
from pathlib import Path

from wheel.wheelfile import WheelFile


def repack(source, destination, version, commit):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+\.dev[0-9]{8}", version):
        raise ValueError(f"Not a dated Nightly version: {version}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a full source commit SHA")
    with WheelFile(source) as original:
        match = original.parsed_filename
        old_name = match["namever"]
        base, sep, short_sha = match["ver"].partition("+git")
        if match["name"] != "fbtriton" or base != version.split(".dev")[0] or not sep:
            raise ValueError(f"Not the fbtriton CI wheel for {version}: {source.name}")
        if not 8 <= len(short_sha) <= 40 or not commit.startswith(short_sha):
            raise ValueError("CI wheel version does not match the source commit")
        new_name = f"fbtriton-{version}"
        metadata = f"{old_name}.dist-info/METADATA"
        runtime = "triton/__init__.py"
        replacements = {}
        for path, pattern, replacement in (
            (metadata, rb"(?m)^Version: " + re.escape(match["ver"].encode()) + rb"(?=\r?$)", f"Version: {version}"),
            (runtime, rb"(?m)^__version__ = [^\r\n]+", f'__version__ = "{version}+fb.git{commit[:8]}"'),
        ):
            body, count = re.subn(pattern, replacement.encode(), original.read(path), count=1)
            if count != 1:
                raise ValueError(f"Cannot update version in {path}")
            replacements[path] = body

        target = destination / (new_name + source.name[len(old_name):])
        destination.mkdir(parents=True, exist_ok=True)
        with WheelFile(target, "w") as nightly:
            for entry in original.infolist():
                name = entry.filename
                if entry.is_dir() or name in (original.record_path, original.record_path + ".jws",
                                              original.record_path + ".p7s"):
                    continue
                data = replacements[name] if name in replacements else original.read(entry)
                output = copy(entry)
                if name.startswith((f"{old_name}.dist-info/", f"{old_name}.data/")):
                    output.filename = new_name + name[len(old_name):]
                nightly.writestr(output, data)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("version")
    parser.add_argument("commit")
    args = parser.parse_args()
    print(repack(args.source, args.destination, args.version, args.commit))


if __name__ == "__main__":
    main()
