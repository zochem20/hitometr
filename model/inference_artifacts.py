"""Process-level cache for fitted inference artifacts."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=32)
def _load(loader, path, revision):
    return loader(path)


def load_artifact(loader, path):
    path = Path(path).resolve()
    info = path.stat()
    return _load(loader, path, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
