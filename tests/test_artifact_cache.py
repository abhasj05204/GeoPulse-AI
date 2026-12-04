from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.cache import ArtifactCache


def test_cache_loads_once_across_threads_and_reloads_replacement(tmp_path):
    file = tmp_path / "model"
    file.write_text("first")
    loads = []
    cache = ArtifactCache(2)

    def loader(path):
        loads.append(path)
        return path.read_text()

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(lambda _: cache.get(file, loader), range(12))) == ["first"] * 12
    assert len(loads) == 1
    replacement = tmp_path / "new"
    replacement.write_text("second")
    replacement.replace(file)
    assert cache.get(file, loader) == "second"
    assert len(loads) == 2
    file.unlink()
    with pytest.raises(FileNotFoundError):
        cache.get(file, loader)


def test_lru_capacity_and_changed_during_load(tmp_path):
    cache = ArtifactCache(1)
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_text("a")
    second.write_text("b")
    loads = []
    def loader(path):
        loads.append(path)
        return path.read_text()
    cache.get(first, loader)
    cache.get(second, loader)
    cache.get(first, loader)
    assert len(loads) == 3
    def unstable(path):
        path.write_text("changed")
        return "stale"
    with pytest.raises(RuntimeError, match="changed"):
        cache.get(first, unstable)
