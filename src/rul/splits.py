"""Deterministic leave-one-bearing-out evaluation splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

DEFAULT_LEARNING_BEARINGS: tuple[str, ...] = (
    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2",
    "Bearing3_1",
    "Bearing3_2",
)


@dataclass(frozen=True)
class BearingFold:
    """One leave-one-bearing-out fold."""

    fold_id: int
    train_bearings: tuple[str, ...]
    held_out_bearing: str

    def __post_init__(self) -> None:
        if self.held_out_bearing in self.train_bearings:
            raise ValueError(
                f"held-out bearing {self.held_out_bearing} overlaps train set"
            )


def leave_one_bearing_out(
    bearings: Sequence[str] | None = None,
) -> list[BearingFold]:
    """Create deterministic LOBO folds.

    Fold order follows the sorted order of unique bearing IDs for determinism
    when an unordered set is passed; for the default Learning-set list the
    project order is preserved.
    """
    if bearings is None:
        ordered = list(DEFAULT_LEARNING_BEARINGS)
    else:
        # Preserve first-seen order for determinism without alphabetical shuffle
        # of the canonical list; if caller passes a set, sort for stability.
        if isinstance(bearings, set):
            ordered = sorted(str(b) for b in bearings)
        else:
            seen: list[str] = []
            for b in bearings:
                sb = str(b)
                if sb not in seen:
                    seen.append(sb)
            ordered = seen

    if len(ordered) < 2:
        raise ValueError("need at least 2 bearings for LOBO")

    folds: list[BearingFold] = []
    for i, held in enumerate(ordered, start=1):
        train = tuple(b for b in ordered if b != held)
        folds.append(BearingFold(fold_id=i, train_bearings=train, held_out_bearing=held))
    return folds


def iter_lobo_folds(bearings: Sequence[str] | None = None) -> Iterator[BearingFold]:
    yield from leave_one_bearing_out(bearings)


def validate_lobo_folds(folds: Sequence[BearingFold], bearings: Sequence[str]) -> None:
    """Validate no train/holdout overlap and each bearing held out once."""
    expected = list(dict.fromkeys(str(b) for b in bearings))
    held = [f.held_out_bearing for f in folds]
    if sorted(held) != sorted(expected):
        raise AssertionError(
            f"held-out bearings {held} do not match expected {expected}"
        )
    if len(held) != len(set(held)):
        raise AssertionError("a bearing is held out more than once")
    for f in folds:
        overlap = set(f.train_bearings) & {f.held_out_bearing}
        if overlap:
            raise AssertionError(f"overlap in fold {f.fold_id}: {overlap}")
        if set(f.train_bearings) | {f.held_out_bearing} != set(expected):
            raise AssertionError(f"fold {f.fold_id} does not cover all bearings")


@dataclass(frozen=True)
class NestedBearingFold:
    """One nested LOBO fold with bearing-independent inner validation."""

    outer_fold_id: int
    outer_train_bearings: tuple[str, ...]
    outer_test_bearing: str
    inner_train_bearings: tuple[str, ...]
    inner_val_bearing: str

    def __post_init__(self) -> None:
        if self.outer_test_bearing in self.outer_train_bearings:
            raise ValueError(
                f"outer test bearing {self.outer_test_bearing} overlaps outer train"
            )
        if self.inner_val_bearing not in self.outer_train_bearings:
            raise ValueError(
                f"inner val bearing {self.inner_val_bearing} not in outer train"
            )
        if self.inner_val_bearing in self.inner_train_bearings:
            raise ValueError(
                f"inner val bearing {self.inner_val_bearing} overlaps inner train"
            )
        if self.outer_test_bearing == self.inner_val_bearing:
            raise ValueError("outer test bearing cannot be inner val bearing")
        if self.outer_test_bearing in self.inner_train_bearings:
            raise ValueError("outer test bearing cannot be in inner train")


def nested_leave_one_bearing_out(
    bearings: Sequence[str] | None = None,
) -> list[NestedBearingFold]:
    """Create deterministic nested LOBO folds with bearing-level inner validation.

    For each outer fold i:
      - outer_test_bearing is held out
      - outer_train_bearings contains the remaining 5 bearings
      - inner_val_bearing is deterministically chosen from outer_train_bearings as index (i - 1) % 5
      - inner_train_bearings contains the other 4 outer training bearings
    """
    if bearings is None:
        ordered = list(DEFAULT_LEARNING_BEARINGS)
    else:
        if isinstance(bearings, set):
            ordered = sorted(str(b) for b in bearings)
        else:
            seen: list[str] = []
            for b in bearings:
                sb = str(b)
                if sb not in seen:
                    seen.append(sb)
            ordered = seen

    if len(ordered) < 3:
        raise ValueError("need at least 3 bearings for nested LOBO")

    nested_folds: list[NestedBearingFold] = []
    for i, held in enumerate(ordered, start=1):
        outer_train = tuple(b for b in ordered if b != held)
        val_idx = (i - 1) % len(outer_train)
        inner_val = outer_train[val_idx]
        inner_train = tuple(b for b in outer_train if b != inner_val)
        nested_folds.append(
            NestedBearingFold(
                outer_fold_id=i,
                outer_train_bearings=outer_train,
                outer_test_bearing=held,
                inner_train_bearings=inner_train,
                inner_val_bearing=inner_val,
            )
        )
    return nested_folds


def filter_bearings(df, bearings: Iterable[str], bearing_col: str = "bearing_id"):
    """Return rows belonging to the given bearings."""
    ids = {str(b) for b in bearings}
    return df[df[bearing_col].astype(str).isin(ids)].copy()

