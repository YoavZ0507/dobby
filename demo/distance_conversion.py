"""Conversion logic for the distance converter."""

from __future__ import annotations

import math

KM_TO_MI = 1 / 1.609344


def km_to_mi(kilometers: float) -> float:
    """Convert a finite number of kilometers to miles."""
    if not math.isfinite(kilometers):
        raise ValueError("distance must be a finite number")
    return kilometers * KM_TO_MI