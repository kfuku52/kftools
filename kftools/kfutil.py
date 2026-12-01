from collections.abc import Mapping
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

ValueT = TypeVar("ValueT")


def add_dict_key_prefix(d: Mapping[object, ValueT], prefix: str) -> dict[str, ValueT]:
    """Return a new mapping with string keys ``f'{prefix}_{key}'``.

    The separator underscore is always included; values are not deep-copied.
    Distinct input keys that produce the same string raise ValueError.
    """
    if not isinstance(d, Mapping):
        raise ValueError("d must be a mapping type (e.g., dict)")
    if not isinstance(prefix, str):
        raise ValueError("prefix must be a string")
    original_keys: dict[str, object] = {}
    for key in d:
        output_key = f"{prefix}_{key}"
        if output_key in original_keys:
            raise ValueError(
                f"Output key {output_key!r} would overwrite input key {original_keys[output_key]!r} with {key!r}"
            )
        original_keys[output_key] = key
    return {output_key: d[key] for output_key, key in original_keys.items()}


def rgb_to_hex(r: float, g: float, b: float) -> str:
    """Convert normalized red, green, and blue channels to ``#RRGGBB``."""
    rgb = [r, g, b]
    for i, channel in enumerate(rgb):
        if isinstance(channel, bool) or (not isinstance(channel, (int, float, np.integer, np.floating))):
            raise ValueError("RGB channel values must be numeric")
        if not np.isfinite(channel):
            raise ValueError("RGB channel values must be finite")
        if (channel < 0) or (channel > 1):
            raise ValueError("RGB channel values must be between 0 and 1")
        rgb[i] = round(float(channel) * 255)
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _validate_rgb_color(color_values: ArrayLike, color_name: str) -> NDArray[np.float64]:
    try:
        raw_color_arr = np.asarray(color_values, dtype=object).reshape(-1)
    except Exception as exc:
        raise ValueError(f"{color_name} must contain exactly 3 channel values") from exc
    if any(isinstance(channel_value, (bool, np.bool_)) for channel_value in raw_color_arr):
        raise ValueError(f"{color_name} channel values must be numeric (bool is not allowed)")
    try:
        color_arr = np.asarray(color_values, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{color_name} must contain exactly 3 channel values") from exc
    if color_arr.shape[0] != 3:
        raise ValueError(f"{color_name} must contain exactly 3 channel values")
    if (not np.isfinite(color_arr).all()) or (np.any(color_arr < 0)) or (np.any(color_arr > 1)):
        raise ValueError(f"{color_name} channel values must be finite numbers between 0 and 1")
    return color_arr


def get_rgb_gradient(
    ncol: int,
    col1: ArrayLike,
    col2: ArrayLike,
    colm: ArrayLike | None = None,
) -> list[list[float]]:
    """Interpolate ``ncol`` normalized RGB colors through a midpoint color."""
    if isinstance(ncol, bool) or (not isinstance(ncol, (int, np.integer))):
        raise ValueError("ncol must be an integer")
    if ncol <= 0:
        return []
    color_inputs = {"col1": col1, "col2": col2, "colm": [0.5, 0.5, 0.5] if colm is None else colm}
    col1, col2, colm = (
        _validate_rgb_color(color_values, color_name) for color_name, color_values in color_inputs.items()
    )
    if ncol == 1:
        return [col1.tolist()]
    t_values = np.linspace(0.0, 1.0, num=ncol, endpoint=True)
    cols = np.empty((ncol, 3), dtype=float)
    left = t_values <= 0.5
    right = ~left
    if left.any():
        w = (t_values[left] / 0.5).reshape(-1, 1)
        cols[left, :] = ((1.0 - w) * col1.reshape(1, 3)) + (w * colm.reshape(1, 3))
    if right.any():
        w = ((t_values[right] - 0.5) / 0.5).reshape(-1, 1)
        cols[right, :] = ((1.0 - w) * colm.reshape(1, 3)) + (w * col2.reshape(1, 3))
    return cols.tolist()
