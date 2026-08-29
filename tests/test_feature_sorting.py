"""Chronological sorting tests for PRONOSTIA measurement indices."""

from __future__ import annotations

from pathlib import Path

from src.features.extract_pronostia_features import list_acc_files_sorted


def test_sort_is_by_numeric_index_not_lexicographic(tmp_path: Path):
    # Lexicographic order would put acc_000100 before acc_00020 if unpadded;
    # with zero-padding, numeric sort still must match index order.
    for idx in [100, 3, 20, 1]:
        (tmp_path / f"acc_{idx:05d}.csv").write_text(
            "0,0,0,0,0.1,0.2\n", encoding="utf-8"
        )
    ordered = [i for i, _ in list_acc_files_sorted(tmp_path)]
    assert ordered == [1, 3, 20, 100]
