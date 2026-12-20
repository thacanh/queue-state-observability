"""Regenerate revision tables or stage inputs for frozen-checkpoint replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "src" / "revision"
RESULTS = ROOT / "results" / "revision"
CONFIG = ROOT / "configs" / "revision"
PHASES = ("J1", "J2", "J3", "J4", "J5")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_references(output):
    inputs = output / "inputs"
    inputs.mkdir()
    references = json.loads((CONFIG / "reference_paths.json").read_text(encoding="utf-8"))
    for name, relative in references.items():
        target = inputs / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)


def stage_replays(output, archive):
    inventory = json.loads((CONFIG / "replay_inputs.json").read_text(encoding="utf-8"))
    if sha256(archive) != inventory["sha256"]:
        raise ValueError(f"Replay archive checksum mismatch: {archive}")
    members = inventory["members"]
    with ZipFile(archive) as package:
        if sorted(package.namelist()) != sorted(members):
            raise ValueError("Replay archive does not match the file inventory")
        for name, expected in sorted(members.items()):
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(name) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if sha256(target) != expected:
                raise ValueError(f"Replay input checksum mismatch: {name}")


def analyze(output):
    shutil.copytree(RESULTS / "replays", output / "replays")
    shutil.copytree(RESULTS / "guard", output / "guard")
    env = os.environ | {"QUEUE_REVISION_WORKSPACE": str(output)}
    for filename, args in (
        ("analyze_revision_replays.py", PHASES),
        ("analyze_guard_followup.py", ()),
    ):
        subprocess.run([sys.executable, "-B", str(CODE / filename), *args], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("analyze", "prepare-replay"):
        command = sub.add_parser(name)
        command.add_argument("--output", type=Path, required=True, help="New output directory")
        if name == "prepare-replay":
            command.add_argument("--asset", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stage_references(output)
    if args.command == "analyze":
        analyze(output)
    else:
        stage_replays(output, args.asset)
    print(output)


if __name__ == "__main__":
    main()
