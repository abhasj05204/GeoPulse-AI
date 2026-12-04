"""Bounded per-process artifact cache, invalidated on file replacement."""
from collections import OrderedDict
from pathlib import Path
from threading import RLock


def fingerprint(path: Path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class ArtifactCache:
    def __init__(self, capacity=8):
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self.capacity = capacity
        self._entries = OrderedDict()
        self._lock = RLock()

    def get(self, path, loader):
        path = Path(path).resolve()
        key = (path, loader)
        with self._lock:
            try:
                signature = fingerprint(path)
            except OSError:
                self._entries.pop(key, None)
                raise
            entry = self._entries.get(key)
            if entry is not None and entry[0] == signature:
                self._entries.move_to_end(key)
                return entry[1]
            self._entries.pop(key, None)
            value = loader(path)
            if fingerprint(path) != signature:
                raise RuntimeError("Artifact changed during loading; retry the request")
            self._entries[key] = (signature, value)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
            return value

    def clear(self):
        with self._lock:
            self._entries.clear()
