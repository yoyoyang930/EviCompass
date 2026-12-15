"""Fixed numerical operators from the final EviCompass manuscript.

Only NumPy is required. The last axis is the native sample/transform axis;
leading axes may contain channels or operands. Intervals are zero-based,
half-open indices relative to the *parent* observation window. Wavelet padding
uses NumPy's ``reflect`` convention (the edge sample is not repeated).

The fractional transform uses a real discrete Hermite basis of a commuting
Harper operator, resolved separately in the even/odd parity subspaces. It is
not a fractional power obtained by raising FFT coefficients to a power.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import re
from typing import Mapping

import numpy as np


B3_FILTER = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
B3_FILTER.setflags(write=False)


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _array(values, name="values"):
    result = np.asarray(values)
    if result.ndim < 1 or result.shape[-1] < 1:
        raise ValueError(f"{name} must have a nonempty last axis")
    if not np.issubdtype(result.dtype, np.number) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numerical observations")
    return result.astype(np.complex128 if np.iscomplexobj(result) else np.float64)


def reflect_indices(indices, length):
    """Map arbitrary integer indices into one parent using reflect padding."""
    length = _integer(length, "length", 1)
    values = np.asarray(indices, dtype=np.int64)
    if length == 1:
        return np.zeros_like(values)
    period = 2 * (length - 1)
    folded = np.mod(values, period)
    return np.where(folded < length, folded, period - folded)


def b3_wavelet(values, levels=3):
    """Return ordered ``A_J, D1, ..., D_J`` undecimated B3 components.

    Every filtering step reflects inside this same parent window. Components
    keep the input shape and satisfy ``values = A_J + sum(D_j)`` to floating
    precision. This numerical primitive accepts any nonempty length; the tool
    executor additionally enforces the manuscript's minimum of 16 samples.
    """
    levels = _integer(levels, "levels", 1)
    approximation = _array(values)
    centers = np.arange(approximation.shape[-1])
    details = {}
    for level in range(1, levels + 1):
        dilation = 1 << (level - 1)
        indices = reflect_indices(centers[:, None] - dilation * np.arange(-2, 3),
                                  approximation.shape[-1])
        smoothed = np.sum(approximation[..., indices] * B3_FILTER, axis=-1)
        details[f"D{level}"] = approximation - smoothed
        approximation = smoothed
    return {f"A{levels}": approximation, **details}


def wavelet_support_radius(level):
    """Return the interior B3 support radius ``2 * (2**level - 1)``."""
    level = _integer(level, "level", 0)
    return 2 * ((1 << level) - 1)


def wavelet_raw_support(parent_length, start, stop, scale):
    """Return actual raw indices needed by a cropped wavelet component.

    ``scale`` is A0, A1, ... or D1, D2, ... . Dependencies are traced backwards
    through *each* filtering level using its actual reflected indices. This
    handles short parents and edge crops without pretending padded values are
    new measurements. D_j has the same structural support as A_j because A_j
    includes every dependency of A_(j-1). No rotated coordinate is a raw index.
    """
    parent_length = _integer(parent_length, "parent_length", 1)
    start = _integer(start, "start", 0)
    stop = _integer(stop, "stop", 0)
    if start >= stop or stop > parent_length:
        raise ValueError("coefficient interval must be nonempty and inside its parent")
    match = re.fullmatch(r"([AD])(\d+)", str(scale))
    if match is None or (match[1] == "D" and int(match[2]) == 0):
        raise ValueError("scale must be A0, A1, ... or D1, D2, ...")
    level = int(match[2])
    indices = np.arange(start, stop, dtype=np.int64)
    for current in range(level, 0, -1):
        dilation = 1 << (current - 1)
        indices = np.unique(reflect_indices(
            indices[:, None] - dilation * np.arange(-2, 3), parent_length))
    return indices


@lru_cache(maxsize=64)
def discrete_hermite_basis(n):
    """Return read-only ``(V, nu)`` for a length-n discrete Hermite basis.

    V is real orthonormal. The periodic Harper matrix is
    ``H = shift + shift.T + diag(2*cos(2*pi*k/n))``. It commutes with the
    uncentered unitary DFT and with index reversal. Its eigenvectors, ordered
    by decreasing eigenvalue separately in the two parity subspaces, are the
    discrete harmonic-oscillator modes used here. Resolving parity before
    eigendecomposition prevents arbitrary mixing of degenerate DFT modes.

    Columns are interleaved in oscillator order: 0,...,n-1 for odd n and
    0,...,n-2,n for even n. Consequently ``DFT @ V = V * (-1j)**nu``.
    Eigenvector signs are made deterministic; they cancel in the operator.
    This is the finite, real Hermite construction behind the manuscript's
    Candan-style DFrFT, with no interpolation or nonunitary approximation.
    """
    n = _integer(n, "n", 2)
    identity = np.eye(n)
    harper = (np.roll(identity, 1, axis=0) + np.roll(identity, -1, axis=0)
              + np.diag(2 * np.cos(2 * np.pi * np.arange(n) / n)))
    even = [identity[:, 0]]
    odd = []
    for k in range(1, (n + 1) // 2):
        even.append((identity[:, k] + identity[:, -k]) / np.sqrt(2.0))
        odd.append((identity[:, k] - identity[:, -k]) / np.sqrt(2.0))
    if n % 2 == 0:
        even.append(identity[:, n // 2])
    orders = np.arange(n) if n % 2 else np.concatenate((np.arange(n - 1), [n]))
    basis = np.empty((n, n), dtype=np.float64)
    for vectors, parity in ((even, 0), (odd, 1)):
        if not vectors:
            continue
        projection = np.column_stack(vectors)
        eigenvalues, eigenvectors = np.linalg.eigh(projection.T @ harper @ projection)
        modes = projection @ eigenvectors[:, np.argsort(eigenvalues)[::-1]]
        signs = np.sign(modes[np.argmax(np.abs(modes), axis=0), np.arange(modes.shape[1])])
        modes *= np.where(signs == 0, 1, signs)
        basis[:, orders % 2 == parity] = modes
    # Detect an inconsistent basis immediately instead of silently returning
    # a unitary operator that fails the required order-one DFT identity.
    expected = basis * np.exp(-0.5j * np.pi * orders)
    if not np.allclose(np.fft.fft(basis, axis=0, norm="ortho"), expected,
                       atol=2e-10, rtol=2e-10):
        raise ArithmeticError("discrete Hermite modes do not diagonalize the DFT")
    basis.setflags(write=False)
    orders.setflags(write=False)
    return basis, orders


def dfrft(values, alpha):
    """Apply the centered unitary discrete fractional Fourier operator.

    The last axis follows ``fftshift(ifftshift(w) @ V @ phase @ V.T)``.
    Order zero is identity, order one is centered unitary FFT, inverse order
    is -alpha, and composition adds orders. Coefficients are complex128.
    """
    values = _array(values)
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    basis, orders = discrete_hermite_basis(values.shape[-1])
    phases = np.exp(-0.5j * np.pi * np.remainder(alpha, 4.0) * orders)
    uncentered = np.fft.ifftshift(values, axes=-1)
    rotated = ((uncentered @ basis) * phases) @ basis.T
    return np.fft.fftshift(rotated, axes=-1)


def cell_intervals(length, cells):
    """Partition an axis into nonempty ordered cells, larger cells first.

    The convention is exactly ``np.array_split(arange(length), cells)`` but
    only boundaries are allocated. The result has shape ``(cells, 2)``.
    """
    length = _integer(length, "length", 1)
    cells = _integer(cells, "cells", 1)
    if cells > length:
        raise ValueError("cells cannot exceed the number of samples")
    widths = np.full(cells, length // cells, dtype=np.int64)
    widths[:length % cells] += 1
    ends = np.cumsum(widths)
    return np.column_stack((ends - widths, ends))


def ordered_cell_summaries(values, q):
    """Return ``[..., q, 4]`` containing mean real/imaginary, RMS and max.

    Cells are ordered in the *input domain*. Time cells and fractional cells
    therefore have different coordinate semantics even when boundaries match.
    """
    values = _array(values)
    summaries = []
    for start, stop in cell_intervals(values.shape[-1], q):
        cell = values[..., start:stop]
        magnitude = np.abs(cell)
        summaries.append(np.stack((cell.real.mean(axis=-1), cell.imag.mean(axis=-1),
                                   np.sqrt(np.mean(magnitude ** 2, axis=-1)),
                                   magnitude.max(axis=-1)), axis=-1))
    return np.stack(summaries, axis=-2)


def paired_readout(values, alpha, q):
    """Return flattened temporal then fractional cell summaries per operand.

    Last-axis size is 4*q at alpha=0 and 8*q otherwise. Only an explicitly
    zero order omits the second branch. Leading operand axes are preserved.
    Each nonzero order calls the actual DFrFT before forming cell statistics.
    """
    values = _array(values)
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    temporal = ordered_cell_summaries(values, q).reshape(values.shape[:-1] + (4 * q,))
    if alpha == 0.0:
        return temporal
    fractional = ordered_cell_summaries(dfrft(values, alpha), q)
    return np.concatenate((temporal, fractional.reshape(temporal.shape)), axis=-1)


def readout_scalar_count(operands, alpha, q):
    """Count actual returned real scalars, including both paired domains."""
    operands = _integer(operands, "operands", 1)
    q = _integer(q, "q", 1)
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    return (4 if alpha == 0.0 else 8) * operands * q


def choose_readout_cells(remaining_return, operands, alpha, length, max_cells=None):
    """Choose common Q fitting the return budget and all operand lengths.

    ``length`` may be one length or a sequence of operand lengths. Returns 0
    if even one cell per operand is unaffordable; the caller must then mark
    the action illegal. Zero-order and nonzero-order costs differ as in the
    manuscript. A reread still pays these returned-scalar costs.
    """
    remaining_return = _integer(remaining_return, "remaining_return", 0)
    operands = _integer(operands, "operands", 1)
    lengths = np.asarray(length)
    if lengths.ndim > 1 or lengths.size == 0:
        raise ValueError("length must be an integer or nonempty sequence of integers")
    if lengths.ndim == 1 and lengths.size != operands:
        raise ValueError("one length is required for each operand")
    shortest = min(_integer(x, "length", 1) for x in lengths.reshape(-1).tolist())
    q = min(shortest, remaining_return // readout_scalar_count(operands, alpha, 1))
    if max_cells is not None:
        q = min(q, _integer(max_cells, "max_cells", 1))
    return q


def localization_energies(components: Mapping[str, np.ndarray], bins=8):
    """Return ``(scale_names, intervals, energies)`` for every supplied scale.

    Input components must share shape. Energies have shape
    ``input.shape[:-1] + (number_of_scales, bins)``. Each entry is mean squared
    magnitude in an ordered *native-time* interval; dict insertion order is
    retained, normally A_J followed by D1,...,D_J. No scale is discarded.
    """
    if not components:
        raise ValueError("components cannot be empty")
    names = tuple(components)
    arrays = [_array(components[name], name) for name in names]
    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("all components must share the same shape")
    intervals = cell_intervals(arrays[0].shape[-1], bins)
    energies = [np.stack([np.mean(np.abs(array[..., start:stop]) ** 2, axis=-1)
                          for start, stop in intervals], axis=-1) for array in arrays]
    return names, intervals, np.stack(energies, axis=-2)


@dataclass(frozen=True)
class AnalysisConfiguration:
    """Metadata required for a direct target-reference comparison.

    ``parent_length`` and ``parent_start`` preserve provenance but do not need
    to match: separate target/reference observations can have different origins.
    They must use the same boundary convention and local transform geometry.
    """
    sampling_interval: float
    local_length: int
    scale: str
    order: float
    cells: int
    boundary: str = "reflect"
    levels: int = 3
    filter_id: str = "b3_1_4_6_4_1_over_16"
    parent_length: int | None = None
    parent_start: int = 0


def validate_reference_compatibility(target: AnalysisConfiguration,
                                     reference: AnalysisConfiguration):
    """Raise ValueError for unmatched sampling, boundaries or readout geometry.

    Returns True on compatibility. A tiny relative tolerance admits equivalent
    decimal sampling intervals; local length, scale, order, Q, filter and level
    settings are otherwise exact matches. Compatibility is not new provenance.
    """
    for name, config in (("target", target), ("reference", reference)):
        if not math.isfinite(config.sampling_interval) or config.sampling_interval <= 0:
            raise ValueError(f"{name} sampling_interval must be positive and finite")
        _integer(config.local_length, f"{name} local_length", 2)
        _integer(config.cells, f"{name} cells", 1)
        _integer(config.levels, f"{name} levels", 1)
        if config.cells > config.local_length or not math.isfinite(config.order):
            raise ValueError(f"{name} has invalid cells or rotation order")
        if config.boundary != "reflect":
            raise ValueError("only within-parent reflect boundaries are supported")
    differences = [field for field in ("local_length", "scale", "order", "cells", "boundary",
                                       "levels", "filter_id")
                   if getattr(target, field) != getattr(reference, field)]
    if not math.isclose(target.sampling_interval, reference.sampling_interval,
                        rel_tol=1e-12, abs_tol=0.0):
        differences.insert(0, "sampling_interval")
    if differences:
        raise ValueError("incompatible target/reference configuration: " + ", ".join(differences))
    return True
