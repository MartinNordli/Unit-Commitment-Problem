from ucpred.harness_lock import HARNESS_FILES, current_hashes, read_lock


def test_lock_covers_all_harness_files():
    assert set(read_lock()) == set(HARNESS_FILES)


def test_harness_files_unchanged():
    lock = read_lock()
    changed = [f for f, h in current_hashes().items() if lock.get(f) != h]
    assert not changed, f"Harness files changed without updating harness.lock (human only): {changed}"
