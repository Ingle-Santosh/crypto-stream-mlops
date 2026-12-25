import os
from pathlib import Path
import shutil

METADATA_FILE = "metadata.json"


def install_bundle(candidate_dir: Path, serving_dir: Path) -> None:
    """Copy a candidate into the serving directory, metadata last.

    The API reloads when metadata.json changes, so it must only appear once every
    other file is in place.
    """
    serving_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(candidate_dir.iterdir(), key=lambda p: p.name == METADATA_FILE)
    for src in files:
        tmp = serving_dir / f".{src.name}.tmp"
        shutil.copyfile(src, tmp)
        os.replace(tmp, serving_dir / src.name)
