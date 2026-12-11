"""Tests for Chest X-Ray dataset splits and zero MD5 leakage."""

from __future__ import annotations

from src.pneumonia_cnn.data import prepare_deduplicated_splits


def test_deduplicated_splits_have_zero_overlap() -> None:
    train_s, valid_s, test_s, audit = prepare_deduplicated_splits()
    assert len(train_s) > 1000
    assert len(valid_s) > 200
    assert len(test_s) > 200

    train_hashes = {s.md5 for s in train_s}
    valid_hashes = {s.md5 for s in valid_s}
    test_hashes = {s.md5 for s in test_s}

    assert train_hashes.isdisjoint(valid_hashes)
    assert train_hashes.isdisjoint(test_hashes)
    assert valid_hashes.isdisjoint(test_hashes)
    assert audit["clean_splits"]["test"]["total"] == len(test_s)
