import os

from shared.health import is_fresh, main, touch


def test_missing_file_is_not_fresh(tmp_path):
    assert not is_fresh(tmp_path / "missing", 30)


def test_recent_file_is_fresh_and_old_file_is_not(tmp_path):
    path = tmp_path / "hb"
    touch(path)
    mtime = path.stat().st_mtime
    assert is_fresh(path, 30, now=mtime + 10)
    assert not is_fresh(path, 30, now=mtime + 31)


def test_main_exit_codes(tmp_path):
    path = tmp_path / "hb"
    assert main([str(path), "30"]) == 1
    touch(path)
    assert main([str(path), "30"]) == 0
    os.utime(path, (0, 0))
    assert main([str(path), "30"]) == 1
    assert main([]) == 2
