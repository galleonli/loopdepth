"""Assemble a patched import tree on the GPU host using the pinned wheel's binaries."""
import argparse
import shutil
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("changed_files", type=Path, help="Directory containing only the exported vllm/ changes")
    p.add_argument("destination", type=Path, help="New directory to use as LOOPDEPTH_OVERLAY")
    a = p.parse_args()
    if "e83c9daa2" not in version("vllm"):
        raise RuntimeError("Expected the original stage-1 vLLM wheel")
    base = Path(find_spec("vllm").origin).parent
    patches = a.changed_files.resolve() / "vllm"
    if not (patches/"config/model.py").is_file():
        raise FileNotFoundError(patches)
    destination = a.destination.resolve()
    destination.mkdir(exist_ok=False)
    package = destination / "vllm"
    package.mkdir()
    for src in base.rglob("*"):
        rel = src.relative_to(base)
        if "__pycache__" in rel.parts:
            continue
        target = package/rel
        if src.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif (patches/rel).is_file():
            shutil.copyfile(patches/rel, target)
        else:
            target.symlink_to(src)
    for patch in patches.rglob("*.py"):
        if not (package/patch.relative_to(patches)).is_file():
            raise RuntimeError(f"Wheel and exported source disagree at {patch}")


if __name__ == "__main__":
    main()
