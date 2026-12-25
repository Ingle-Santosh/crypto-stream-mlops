from pathlib import Path


def bundle_version(model_dir: Path) -> int | None:
    """Modification time of metadata.json, which training writes last."""
    try:
        return (model_dir / "metadata.json").stat().st_mtime_ns
    except FileNotFoundError:
        return None
