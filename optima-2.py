#!/usr/bin/env python3
"""
Optima: check, compress and optimize anything with Universal TurboQuant.

One file holds everything:

  1. Universal TurboQuant, a data-oblivious vector quantizer (Zandieh et al.,
     arXiv:2504.19874) generalized to any shape, dtype, dimension and bit-width.
  2. The packer: format-aware compression for AI models (safetensors, GGUF,
     PyTorch, NumPy), 3D and game files (Blender .blend, glTF, WAV, zip packs,
     folders) and anything else. It uses TurboQuant where approximation is
     allowed and the best lossless filter + codec everywhere else, on all CPU
     cores, and its output is identical for any thread count. zstd-compressed
     files (including .blend files Blender 5+ saves compressed by default) are
     unwrapped, packed from the inside and recompressed exactly on restore.
  3. A light local AI (a ~1.6k-parameter NumPy network) that labels 16 KB
     windows of unknown files: text, float32/16, bfloat16, audio, compressed,
     other binary. No cloud, no large model.
  4. A local interface: import a file or folder, inspect it, run a real test
     pack, verify the round trip part by part, then save or download.

Usage
-----
  python optima.py                        open the interface in your browser
  python optima.py pack  model.safetensors           -> model.safetensors.tqz
  python optima.py pack  MyGame/ --aggressive -o game.tqz
  python optima.py pack  data.bin --lossless
  python optima.py pack  scene.blend                  (Blender files: always lossless)
  python optima.py unpack game.tqz -o restored/
  python optima.py unpack scene.blend.tqz --plain     (if this computer's zstd differs)
  python optima.py info   game.tqz
  python optima.py scan   weird_file.bin            (what the light AI sees)
  python optima.py selftest                         (TurboQuant vs the paper)

Archives keep the .tqz extension and format, so archives made before the
rename still open. Lossy rules: by default only AI tensors are approximated;
--aggressive adds meshes, audio and float data found inside unknown files;
--lossless approximates nothing.

The interface listens on 127.0.0.1 only. Its link carries a session key that
every request must present, so neither web pages nor other users of this
computer can use it.

Needs Python 3.10+ and numpy. Optional: zstandard (faster, smaller archives).
"""
from __future__ import annotations

import argparse
import ast
import base64
import glob
import bz2
import hashlib
import http.server
import io
import json
import lzma
import math
import mmap
import os
import pickletools
import re
import secrets
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
import wave
import webbrowser
import zipfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional

import numpy as np

try:
    import zstandard as _zstd
except Exception:  # pragma: no cover
    _zstd = None

__version__ = "1.0"


# ############################################################################
#  Part 1 of 4: Universal TurboQuant (the quantizer)
# ############################################################################

_MAGIC = b"UTQ1"
_FORMAT_VERSION = 1
MAX_BITS = 8
_DEFAULT_BLOB_BLOCK = 256       # block length for axis=None
_MAX_DENSE_DIM = 2048           # longer vectors are split into blocks
_DEFAULT_SPLIT_BLOCK = 1024     # block length used when splitting long vectors
_QJL_SCALE = math.sqrt(math.pi / 2.0)


# ════════════════════════════════════════════════════════════════════════════
#  Codebooks: Lloyd-Max for one coordinate of a uniform point on S^{d-1}
# ════════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=None)
def _sphere_coordinate_grid(d: int):
    """Discretize the law of x = <u, e1>, u ~ Unif(S^{d-1}).

    Density f(x) ∝ (1 - x²)^{(d-3)/2}. Substituting x = cos θ gives weights
    ∝ sin^{d-2} θ dθ, which is smooth for every d ≥ 2 (no endpoint
    singularities), so a uniform θ-grid is an accurate quadrature.
    """
    sigma = 1.0 / math.sqrt(d)
    half = min(math.pi / 2.0, 16.0 * sigma)          # mass is within ~±16σ
    theta = np.linspace(math.pi / 2.0 - half, math.pi / 2.0 + half, 1 << 18)
    x = np.cos(theta)[::-1].copy()                    # ascending
    logw = (d - 2) * np.log(np.maximum(np.sin(theta), 1e-300))
    w = np.exp(logw - logw.max())[::-1].copy()
    w /= w.sum()
    cw = np.concatenate([[0.0], np.cumsum(w)])
    cxw = np.concatenate([[0.0], np.cumsum(w * x)])
    cx2w = np.concatenate([[0.0], np.cumsum(w * x * x)])
    return x, cw, cxw, cx2w


def _bin_stats(d: int, c: np.ndarray):
    x, cw, cxw, cx2w = _sphere_coordinate_grid(d)
    edges = (c[1:] + c[:-1]) / 2.0
    k = np.searchsorted(x, edges)
    b = np.concatenate([[0], k, [x.size]])
    mass = cw[b[1:]] - cw[b[:-1]]
    m1 = cxw[b[1:]] - cxw[b[:-1]]
    m2 = cx2w[b[1:]] - cx2w[b[:-1]]
    return mass, m1, m2


def _lloyd_max(d: int, b: int) -> np.ndarray:
    """Lloyd-Max iterations from equal-mass quantiles (pure, uncached)."""
    levels = 1 << b
    if b == 0:
        return np.zeros(1)
    if d == 1:                                   # coordinate is exactly ±1
        return np.where(np.arange(levels) < levels // 2, -1.0, 1.0)
    x, cw, cxw, _ = _sphere_coordinate_grid(d)
    q = (np.arange(levels) + 0.5) / levels
    c = np.interp(q, cw[1:], x)
    tol = 1e-12 / math.sqrt(d)
    bnd = np.empty(levels + 1, dtype=np.intp)
    bnd[0], bnd[-1] = 0, x.size
    for _ in range(5000):
        bnd[1:-1] = np.searchsorted(x, (c[1:] + c[:-1]) / 2.0)
        cwb, cxb = cw[bnd], cxw[bnd]
        mass, m1 = cwb[1:] - cwb[:-1], cxb[1:] - cxb[:-1]
        new = np.where(mass > 0, m1 / np.maximum(mass, 1e-300), c)
        new = (new - new[::-1]) / 2.0            # enforce symmetry
        if np.max(np.abs(new - c)) < tol:
            c = new
            break
        c = new
    return c


# Codebooks for d = 256 (the packer's block size), b = 0..8, exactly as _lloyd_max
# computes them: skips ~0.2-0.5 s of start-up work per process and makes encode
# and decode use identical constants on every machine. Checked by the self-test.
_PRECOMPUTED_B64 = {256: (
    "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"
    "PzSFUaSnF88/suxRwns00T8="
)}  # @@CODEBOOKS@@
_PRECOMPUTED: dict = {}
_CB_CACHE: dict = {}
_CB_LOCK = threading.Lock()


def _precomputed(d: int, b: int):
    if _PRECOMPUTED_B64.get(d) is None:
        return None
    if d not in _PRECOMPUTED:
        import base64
        flat = np.frombuffer(base64.b64decode(_PRECOMPUTED_B64[d]), "<f8")
        tables, o = [], 0
        for k in range(MAX_BITS + 1):
            tables.append(flat[o:o + (1 << k)].copy())
            o += 1 << k
        _PRECOMPUTED[d] = tables
    return _PRECOMPUTED[d][b].copy()


def codebook(d: int, bits: int) -> np.ndarray:
    """Optimal (Lloyd-Max) centroids for `bits`-bit quantization of one
    coordinate of a random unit vector in R^d. Sorted ascending, read-only."""
    if not (0 <= bits <= MAX_BITS) or int(bits) != bits:
        raise ValueError(f"codebook bits must be an integer in [0, {MAX_BITS}]")
    if d < 1:
        raise ValueError("dimension must be >= 1")
    key = (int(d), int(bits))
    c = _CB_CACHE.get(key)
    if c is None:
        with _CB_LOCK:                            # one thread computes, others wait
            c = _CB_CACHE.get(key)
            if c is None:
                c = _precomputed(*key)
                if c is None:
                    c = _lloyd_max(*key)
                c.setflags(write=False)
                _CB_CACHE[key] = c
    return c


def _coord_mse(d: int, b: int) -> float:
    """Expected squared error of one coordinate (unit-norm input)."""
    if d == 1:
        return 0.0 if b >= 1 else 1.0
    c = codebook(d, b)
    mass, m1, m2 = _bin_stats(d, c)
    return float(np.sum(m2 - 2 * c * m1 + c * c * mass))


def _split_bits(bits: float, d: int):
    """Spend a (possibly fractional) per-coordinate budget over d coordinates.
    Returns (lo, n_hi): the first n_hi rotated coords get lo+1 bits, the rest lo."""
    lo = int(math.floor(bits + 1e-9))
    n_hi = int(round((bits - lo) * d))
    if n_hi >= d:
        lo, n_hi = lo + 1, 0
    lo = min(lo, MAX_BITS)
    if lo == MAX_BITS:
        n_hi = 0
    return lo, n_hi


def expected_mse(d: int, bits: float) -> float:
    """Theoretical E||u - û||² for a unit vector u in R^d (TurboQuant_mse)."""
    lo, n_hi = _split_bits(bits, d)
    tot = (d - n_hi) * _coord_mse(d, lo)
    if n_hi:
        tot += n_hi * _coord_mse(d, lo + 1)
    return tot


# ════════════════════════════════════════════════════════════════════════════
#  Random matrices (regenerated from the seed — never stored)
# ════════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=32)
def _rotation(d: int, seed: int) -> np.ndarray:
    """Haar-uniform random orthogonal matrix."""
    rng = np.random.default_rng([seed & 0xFFFFFFFF, d, 0x7A11])
    g = rng.standard_normal((d, d))
    qm, r = np.linalg.qr(g)
    qm *= np.where(np.diag(r) < 0, -1.0, 1.0)
    qm.setflags(write=False)
    return qm


@lru_cache(maxsize=32)
def _qjl_matrix(d: int, seed: int) -> np.ndarray:
    """i.i.d. N(0,1) sketch matrix S for the 1-bit QJL residual code."""
    rng = np.random.default_rng([seed & 0xFFFFFFFF, d, 0x9A1])
    s = rng.standard_normal((d, d))
    s.setflags(write=False)
    return s


# ════════════════════════════════════════════════════════════════════════════
#  Bit packing
# ════════════════════════════════════════════════════════════════════════════

def _pack(idx: np.ndarray, b: int) -> bytes:
    if b == 0 or idx.size == 0:
        return b""
    shifts = np.arange(b, dtype=np.uint8)
    bits = (idx.reshape(-1, 1).astype(np.uint8) >> shifts) & 1
    return np.packbits(bits.ravel(), bitorder="little").tobytes()


def _unpack(buf, b: int, count: int) -> np.ndarray:
    """Inverse of _pack. Eight b-bit codes occupy exactly b bytes, so each group
    is read as one little-endian uint64 and split with shifts."""
    if b == 0 or count == 0:
        return np.zeros(count, dtype=np.uint8)
    raw = np.frombuffer(buf, dtype=np.uint8)
    g = -(-count // 8)
    words = np.zeros((g, 8), np.uint8)
    need = g * b
    if raw.size >= need:
        words[:, :b] = raw[:need].reshape(g, b)
    else:
        tmp = np.zeros(need, np.uint8)
        tmp[:raw.size] = raw
        words[:, :b] = tmp.reshape(g, b)
    w = words.view("<u8").reshape(g, 1)
    vals = (w >> (np.arange(8, dtype=np.uint64) * np.uint64(b))) & np.uint64((1 << b) - 1)
    return vals.reshape(-1)[:count].astype(np.uint8)


_LUTS: dict = {}


def _nearest_lut(c: np.ndarray):
    """Bucket table for exact nearest-centroid search (None if unsuitable)."""
    key = c.tobytes()
    if key not in _LUTS:
        e = (c[1:] + c[:-1]) / 2.0
        gap = float(np.diff(e).min())
        lut = None
        if gap > 0:
            step = gap / 2.0                      # <= 1 boundary per bucket
            lo, inv = float(e[0]), 1.0 / step
            k = int((float(e[-1]) - lo) * inv) + 3
            if k <= (1 << 20):
                starts = lo + np.arange(k) * step
                lut = (lo, inv, k, np.searchsorted(e, starts).astype(np.intp),
                       np.concatenate([e, [np.inf]]), np.concatenate([[-np.inf], e]))
        _LUTS[key] = lut
    return _LUTS[key]


def _nearest(y: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid = number of decision edges strictly below y
    (identical to searchsorted(edges, y)), via a bucket table + exact fix-ups."""
    if c.size == 1:
        return np.zeros(y.shape, dtype=np.uint8)
    if c.size == 2:
        return (y > (c[0] + c[1]) / 2.0).astype(np.uint8)
    t = _nearest_lut(c)
    if t is None:
        return np.searchsorted((c[1:] + c[:-1]) / 2.0, y).astype(np.uint8)
    lo, inv, k, lut, ep, em = t
    pos = (y - lo) * inv
    np.clip(pos, 0, k - 1, out=pos)
    idx = lut[pos.astype(np.intp)]
    idx += ep[idx] < y                    # bucket guess is within +-1-2 of the
    idx += ep[idx] < y                    # true count; these compares make it exact
    idx -= em[idx] >= y
    return idx.astype(np.uint8)


# ════════════════════════════════════════════════════════════════════════════
#  Container / dtype adapters  ("anything in, same thing out")
# ════════════════════════════════════════════════════════════════════════════

def _to_numpy(x: Any):
    meta: dict = {"container": "numpy"}
    mod = type(x).__module__ or ""
    if mod.startswith("torch"):
        meta["container"] = "torch"
        meta["torch_dtype"] = str(x.dtype).replace("torch.", "")
        meta["device"] = str(x.device)
        t = x.detach().cpu()
        if t.is_complex():
            t = t.resolve_conj()
        try:
            arr = t.numpy()
        except (TypeError, RuntimeError):         # bf16, fp8, …
            arr = t.float().numpy()
    elif isinstance(x, np.ndarray):
        arr = x
    elif isinstance(x, (list, tuple)):
        meta["container"] = "list"
        arr = np.asarray(x)
    elif isinstance(x, (int, float, complex, bool, np.generic)):
        meta["container"] = "scalar"
        arr = np.asarray(x)
    else:
        try:
            arr = np.asarray(x)
        except TypeError:
            if hasattr(x, "get"):                  # CuPy and friends
                arr = np.asarray(x.get())
            else:
                raise
    if arr.dtype.kind == "O":
        arr = arr.astype(np.float64)
    if arr.dtype.kind not in "fciub":
        raise TypeError(f"cannot quantize dtype {arr.dtype}")
    return arr, meta


def _restore(arr: np.ndarray, dtype_str: str, meta: dict):
    dt = np.dtype(dtype_str)
    if dt.kind in "iu":
        info = np.iinfo(dt)
        arr = np.clip(np.rint(arr), info.min, info.max).astype(dt)
    elif dt.kind == "b":
        arr = arr > 0.5
    else:
        arr = arr.astype(dt, copy=False)
    container = meta.get("container", "numpy")
    if container == "torch":
        import torch  # lazy

        t = torch.from_numpy(np.ascontiguousarray(arr))
        return t.to(device=meta.get("device", "cpu"),
                    dtype=getattr(torch, meta["torch_dtype"]))
    if container == "list":
        return arr.tolist()
    if container == "scalar":
        return arr.reshape(()).item()
    return arr


# ════════════════════════════════════════════════════════════════════════════
#  QuantizedTensor: the compressed object + portable byte format
# ════════════════════════════════════════════════════════════════════════════

_SEGMENTS = ("norms", "gamma", "codes_hi", "codes_lo", "qjl", "means")


@dataclass
class QuantizedTensor:
    header: dict
    norms: bytes = b""
    gamma: bytes = b""
    codes_hi: bytes = b""
    codes_lo: bytes = b""
    qjl: bytes = b""
    means: bytes = b""
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    # ── sizes ──────────────────────────────────────────────────────────────
    @property
    def shape(self):
        return tuple(self.header["orig_shape"])

    @property
    def n_elements(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def nbytes(self) -> int:
        """Payload bytes (codes + norms), excluding the small JSON header."""
        return sum(len(getattr(self, s)) for s in _SEGMENTS)

    @property
    def bits_per_element(self) -> float:
        """Real storage cost per original element (complex counts as 1)."""
        return 8.0 * self.nbytes / max(1, self.n_elements)

    @property
    def compression_ratio(self) -> float:
        orig = self.n_elements * np.dtype(self.header["orig_dtype"]).itemsize
        return orig / max(1, self.nbytes)

    def __repr__(self):
        h = self.header
        return (f"QuantizedTensor(shape={self.shape}, dtype={h['orig_dtype']}, "
                f"mode={h['mode']}, bits={h['bits']}, block={h['block']}, "
                f"{self.bits_per_element:.3f} bits/elem, "
                f"{self.compression_ratio:.1f}x smaller)")

    # ── serialization ─────────────────────────────────────────────────────
    def to_bytes(self) -> bytes:
        h = dict(self.header)
        h["segments"] = [len(getattr(self, s)) for s in _SEGMENTS]
        hj = json.dumps(h, separators=(",", ":")).encode()
        return _MAGIC + struct.pack("<I", len(hj)) + hj + b"".join(
            getattr(self, s) for s in _SEGMENTS)

    @classmethod
    def from_bytes(cls, blob: bytes) -> "QuantizedTensor":
        blob = memoryview(blob).cast("B")
        if bytes(blob[:4]) != _MAGIC:
            raise ValueError("not a UniversalTurboQuant blob")
        (hl,) = struct.unpack("<I", blob[4:8])
        h = json.loads(bytes(blob[8:8 + hl]).decode())
        if h.get("version", 0) > _FORMAT_VERSION:
            raise ValueError("blob written by a newer format version")
        pos, segs = 8 + hl, {}
        for name, n in zip(_SEGMENTS, h.pop("segments")):
            segs[name] = blob[pos:pos + n]
            pos += n
        return cls(header=h, **segs)

    # ── decoding ──────────────────────────────────────────────────────────
    def _rows_rotated(self):
        """Return (Y_mse, norms, gamma, z) in the rotated, unit-norm domain."""
        if "rot" in self._cache:
            return self._cache["rot"]
        h = self.header
        n, d = h["n_rows"], h["block"]
        lo, n_hi = h["lo"], h["n_hi"]
        ndt = np.dtype(h["norm_dtype"])
        norms = np.frombuffer(self.norms, dtype=ndt).astype(np.float64)
        y = np.empty((n, d))
        if n_hi:
            idx = _unpack(self.codes_hi, lo + 1, n * n_hi).reshape(n, n_hi)
            y[:, :n_hi] = codebook(d, lo + 1)[idx]
        idx = _unpack(self.codes_lo, lo, n * (d - n_hi)).reshape(n, d - n_hi)
        y[:, n_hi:] = codebook(d, lo)[idx]
        gamma = z = None
        if h["mode"] == "prod":
            gamma = np.frombuffer(self.gamma, dtype=ndt).astype(np.float64)
            zb = np.unpackbits(np.frombuffer(self.qjl, dtype=np.uint8),
                               count=n * d, bitorder="little")
            z = zb.reshape(n, d).astype(np.float64) * 2.0 - 1.0
        self._cache["rot"] = (y, norms, gamma, z)
        return self._cache["rot"]

    def _decode_rows(self) -> np.ndarray:
        h = self.header
        n, d = h["n_rows"], h["block"]
        if n == 0:
            return np.zeros((0, d))
        y, norms, gamma, z = self._rows_rotated()
        if h["mode"] == "prod":                  # new array: cached y stays intact
            s = _qjl_matrix(d, h["seed"])
            y = y + (gamma * (_QJL_SCALE / d))[:, None] * (z @ s)
        out = (y @ _rotation(d, h["seed"])) * norms[:, None]
        if h.get("center"):
            out += np.frombuffer(self.means, dtype=np.dtype(h["mean_dtype"]))[:, None]
        return out

    def decode(self):
        h = self.header
        rows = self._decode_rows()
        work_shape = tuple(h["work_shape"])
        if h["axis"] is None:
            total = int(np.prod(work_shape)) if work_shape else 1
            work = rows.ravel()[:total].reshape(work_shape)
        else:
            dw = work_shape[-1]
            work = rows.reshape(-1, h["n_blocks"] * h["block"])[:, :dw]
            work = work.reshape(work_shape)
        if h["complex"]:
            work = np.ascontiguousarray(work).view(np.complex128)
        if h["axis"] is not None and h["axis_moved"] is not None:
            work = np.moveaxis(work, -1, h["axis_moved"])
        work = work.reshape(self.shape)
        return _restore(work, h["orig_dtype"], h["meta"])


# ════════════════════════════════════════════════════════════════════════════
#  The quantizer
# ════════════════════════════════════════════════════════════════════════════

class UniversalTurboQuant:
    """TurboQuant for any data.

    Parameters
    ----------
    bits : float in [0, 8]
        Average bits per coordinate for the codes (fractional allowed).
        In mode="prod" this includes the 1 QJL bit, so bits must be >= 1.
    mode : "mse" | "prod"
        "mse"  -> best reconstruction (TurboQuant_mse).
        "prod" -> unbiased inner products (TurboQuant_prod: (bits-1)-bit MSE
                  stage + 1-bit QJL on the residual).
    seed : int
        Selects the random rotation / sketch. Stored in the output, so
        decoding never needs this object.
    axis : int or None
        Axis holding the vectors (default: last). None = "blob" mode: the
        whole array is flattened and compressed in blocks of `block_size`.
    block_size : int or None
        Vector length used internally. Default: the full vector if it is
        <= 2048 long (else 1024-long blocks); 256 in blob mode.
    norm_dtype : "float16" | "float32" | "float64"
        Precision of the per-block scale (and QJL residual norm).
    center : False | True | "auto"
        Subtract and store each block's mean before quantizing. Big win for
        data with an offset (positions, UVs, DC-shifted signals): the error
        then scales with the block's variation, not its distance from 0.
        "auto" turns it on when block means hold > 5% of the energy.
    """

    def __init__(self, bits: float = 4.0, mode: str = "mse", seed: int = 0,
                 axis: Optional[int] = -1, block_size: Optional[int] = None,
                 norm_dtype: str = "float32", center=False):
        if mode not in ("mse", "prod"):
            raise ValueError("mode must be 'mse' or 'prod'")
        bits = float(bits)
        lo_b = 1.0 if mode == "prod" else 0.0
        hi_b = MAX_BITS + (1 if mode == "prod" else 0)
        if not (lo_b <= bits <= hi_b):
            raise ValueError(f"bits must be in [{lo_b:g}, {hi_b:g}] for mode={mode!r}")
        if block_size is not None and int(block_size) < 1:
            raise ValueError("block_size must be >= 1")
        if np.dtype(norm_dtype).kind != "f":
            raise ValueError("norm_dtype must be a float dtype")
        self.bits, self.mode, self.seed = bits, mode, int(seed)
        self.axis = axis
        self.block_size = None if block_size is None else int(block_size)
        self.norm_dtype = np.dtype(norm_dtype).name
        if center not in (False, True, "auto"):
            raise ValueError("center must be False, True or 'auto'")
        self.center = center

    def __repr__(self):
        return (f"UniversalTurboQuant(bits={self.bits:g}, mode={self.mode!r}, "
                f"seed={self.seed}, axis={self.axis}, block_size={self.block_size})")

    # ── layout: anything -> (n_rows, block) float64 ───────────────────────
    def _layout(self, x):
        arr, meta = _to_numpy(x)
        orig_shape, orig_dtype = arr.shape, arr.dtype.str
        if arr.ndim == 0:
            arr = arr.reshape(1)
        axis_moved = None
        if self.axis is not None:
            ax = self.axis
            if not -arr.ndim <= ax < arr.ndim:
                raise ValueError(f"axis {ax} out of range for shape {orig_shape}")
            ax %= arr.ndim
            if ax != arr.ndim - 1:
                arr = np.moveaxis(arr, ax, -1)
                axis_moved = ax
        is_complex = arr.dtype.kind == "c"
        if is_complex:
            work = np.ascontiguousarray(arr, dtype=np.complex128).view(np.float64)
        elif self.axis is None and arr.dtype.kind == "f":
            work = arr                                      # cast happens once, below
        else:
            work = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(work)):
            raise ValueError("input contains NaN or Inf")
        work_shape = work.shape

        if self.axis is None:                               # blob mode
            total = work.size
            blk = self.block_size or _DEFAULT_BLOB_BLOCK
            blk = max(1, min(blk, total))
            nb = -(-total // blk)
            rows = np.empty(nb * blk)
            rows[:total] = work.reshape(-1)
            rows[total:] = 0.0
            rows = rows.reshape(nb, blk)
        else:                                               # vector mode
            dw = work_shape[-1]
            if self.block_size:
                blk = self.block_size
            else:
                blk = dw if dw <= _MAX_DENSE_DIM else _DEFAULT_SPLIT_BLOCK
            blk = max(1, min(blk, max(dw, 1)))
            nb = -(-dw // blk) if dw else 0
            lead = int(np.prod(work_shape[:-1])) if len(work_shape) > 1 else 1
            mat = work.reshape(lead, dw)
            if nb * blk != dw:
                mat = np.pad(mat, ((0, 0), (0, nb * blk - dw)))
            rows = mat.reshape(lead * nb, blk)

        header = dict(
            version=_FORMAT_VERSION, mode=self.mode, bits=self.bits,
            seed=self.seed, axis=self.axis, axis_moved=axis_moved,
            block=int(blk), n_blocks=int(nb), n_rows=int(rows.shape[0]),
            orig_shape=list(orig_shape), orig_dtype=orig_dtype,
            work_shape=list(work_shape), complex=bool(is_complex),
            norm_dtype=self.norm_dtype, meta=meta,
        )
        return rows, header

    # ── encode ────────────────────────────────────────────────────────────
    def encode(self, x) -> QuantizedTensor:
        """Quantize any array-like. Returns a QuantizedTensor."""
        X, h = self._layout(x)
        n, d = X.shape
        mse_bits = self.bits - 1.0 if self.mode == "prod" else self.bits
        lo, n_hi = _split_bits(mse_bits, d)
        h["lo"], h["n_hi"] = lo, n_hi
        h["effective_code_bits"] = (
            (n_hi * (lo + 1) + (d - n_hi) * lo) / d
            + (1.0 if self.mode == "prod" else 0.0))
        qt = QuantizedTensor(header=h)
        if n == 0:
            return qt

        center = self.center
        if center == "auto":
            mu = X.mean(1)
            tot = float(np.einsum("ij,ij->", X, X))
            center = tot > 0 and float((mu * mu).sum()) * d > 0.05 * tot
        h["center"] = bool(center and d > 1)
        if h["center"]:
            mdt = "float64" if self.norm_dtype == "float64" else "float32"
            mu = X.mean(1).astype(mdt)
            h["mean_dtype"] = mdt
            qt.means = mu.tobytes()
            X = X - mu.astype(np.float64)[:, None]
        norms = np.sqrt(np.einsum("ij,ij->i", X, X))
        safe = np.where(norms > 0, norms, 1.0)
        y = (X / safe[:, None]) @ _rotation(d, self.seed).T   # y = Π u

        c_hi = codebook(d, lo + 1) if n_hi else None
        c_lo = codebook(d, lo)
        idx_lo = _nearest(y[:, n_hi:], c_lo)
        qt.codes_lo = _pack(idx_lo, lo)
        if n_hi:
            idx_hi = _nearest(y[:, :n_hi], c_hi)
            qt.codes_hi = _pack(idx_hi, lo + 1)
        qt.norms = norms.astype(self.norm_dtype).tobytes()

        if self.mode == "prod":
            y_hat = np.empty_like(y)
            y_hat[:, n_hi:] = c_lo[idx_lo]
            if n_hi:
                y_hat[:, :n_hi] = c_hi[idx_hi]
            r = y - y_hat
            gamma = np.sqrt(np.einsum("ij,ij->i", r, r))
            z = (r @ _qjl_matrix(d, self.seed).T) >= 0.0      # sign(S r)
            qt.gamma = gamma.astype(self.norm_dtype).tobytes()
            qt.qjl = np.packbits(z.ravel(), bitorder="little").tobytes()
        return qt

    # ── decode ────────────────────────────────────────────────────────────
    @staticmethod
    def decode(qt: "QuantizedTensor | bytes"):
        """Reconstruct; returns the same container/dtype/shape as the input."""
        if isinstance(qt, (bytes, bytearray, memoryview)):
            qt = QuantizedTensor.from_bytes(qt)
        return qt.decode()

    def roundtrip(self, x):
        return self.decode(self.encode(x))

    # ── compressed-domain inner products ──────────────────────────────────
    @staticmethod
    def scores(queries, qt: QuantizedTensor) -> np.ndarray:
        """<query, x̂_i> for every stored vector, without decompressing.

        queries: (..., D) or (D,) real array, D = stored vector length.
        Returns shape  queries.shape[:-1] + stored_leading_shape.
        Unbiased estimate of <query, x_i> when the tensor used mode="prod".
        """
        h = qt.header
        if h["axis"] is None:
            raise ValueError("scores() needs vector-mode data (axis != None)")
        if h["complex"]:
            raise ValueError("scores() supports real data only")
        q, _ = _to_numpy(queries)
        q = np.asarray(q, dtype=np.float64)
        dw = h["work_shape"][-1]
        if q.shape[-1] != dw:
            raise ValueError(f"query length {q.shape[-1]} != stored length {dw}")
        qlead = q.shape[:-1]
        d, nb = h["block"], h["n_blocks"]
        q = q.reshape(-1, dw)
        if nb * d != dw:
            q = np.pad(q, ((0, 0), (0, nb * d - dw)))
        qr = q.reshape(-1, nb, d) @ _rotation(d, h["seed"]).T          # Π q
        lead_shape = tuple(h["work_shape"][:-1])
        nvec = h["n_rows"] // max(nb, 1)
        if h["n_rows"] == 0:
            return np.zeros(qlead + lead_shape)
        y, norms, gamma, z = qt._rows_rotated()
        y = y.reshape(nvec, nb, d)
        nrm = norms.reshape(nvec, nb)
        out = np.einsum("mkb,nkb,nk->mn", qr, y, nrm, optimize=True)
        if h.get("center"):
            mu = np.frombuffer(qt.means, dtype=np.dtype(h["mean_dtype"])).reshape(nvec, nb)
            out += np.einsum("mk,nk->mn", q.reshape(-1, nb, d).sum(-1), mu)
        if h["mode"] == "prod":
            qs = qr @ _qjl_matrix(d, h["seed"]).T                         # S Π q
            coef = nrm * gamma.reshape(nvec, nb) * (_QJL_SCALE / d)
            out += np.einsum("mkb,nkb,nk->mn", qs, z.reshape(nvec, nb, d),
                             coef, optimize=True)
        return out.reshape(qlead + lead_shape)

    @staticmethod
    def expected_mse(d: int, bits: float) -> float:
        return expected_mse(d, bits)


# ════════════════════════════════════════════════════════════════════════════
#  One-liners
# ════════════════════════════════════════════════════════════════════════════

def compress(x, bits: float = 4.0, mode: str = "mse", axis: Optional[int] = None,
             **kw) -> bytes:
    """Compress anything to a self-describing byte string.
    Defaults to blob mode (axis=None) so it works on any shape."""
    return UniversalTurboQuant(bits=bits, mode=mode, axis=axis, **kw).encode(x).to_bytes()


def decompress(blob: bytes):
    """Inverse of compress(); returns the original container, dtype and shape."""
    return QuantizedTensor.from_bytes(blob).decode()


# ════════════════════════════════════════════════════════════════════════════
#  Self-test / benchmark
# ════════════════════════════════════════════════════════════════════════════

def _selftest():
    import time

    rng = np.random.default_rng(0)
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    print("0) Embedded d=256 codebooks match a fresh Lloyd-Max run")
    check("embedded codebooks exact",
          all(np.array_equal(codebook(256, b), _lloyd_max(256, b)) for b in range(MAX_BITS + 1)))

    print("1) MSE distortion, unit vectors, d=1536 (paper: ≈0.36, 0.117, 0.03, 0.009;")
    print("   unrounded Lloyd-Max values: 0.3634, 0.1175, 0.03454, 0.009497)")
    d, n = 1536, 2000
    x = rng.standard_normal((n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    paper = {1: 0.3634, 2: 0.1175, 3: 0.03454, 4: 0.009497}
    print(f"     {'bits':>5} {'measured':>10} {'theory':>10} {'paper':>8} {'bound':>8}")
    prev = None
    for b in (0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8):
        uq = UniversalTurboQuant(bits=b)
        xh = uq.decode(uq.encode(x))
        mse = float(np.mean(np.sum((x - xh) ** 2, axis=1)))
        th = expected_mse(d, b)
        bound = math.sqrt(3) * math.pi / 2 * 4.0 ** (-b)
        pp = f"{paper[b]:.3f}" if b in paper else ""
        print(f"     {b:>5} {mse:>10.5f} {th:>10.5f} {pp:>8} {bound:>8.4f}")
        if b in paper:
            check(f"b={b} matches paper", abs(mse - paper[b]) / paper[b] < 0.12)
        check(f"b={b} within theory", abs(mse - th) / th < 0.05)
        if prev is not None:
            check(f"b={b} improves on fewer bits", mse < prev)
        prev = mse

    print("\n2) Inner products, mode='prod', over the algorithm's randomness")
    print("   (paper var·d: ≈1.57, 0.56, 0.18, 0.047)")
    d, n, n_seeds = 256, 100, 300
    pv = {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}
    for b in (1, 2, 3, 4):
        errs = []
        for seed in range(1000, 1000 + n_seeds):     # fresh rotation + sketch
            xs = rng.standard_normal((n, d))
            xs /= np.linalg.norm(xs, axis=1, keepdims=True)
            q = rng.standard_normal(d)
            q /= np.linalg.norm(q)
            uq = UniversalTurboQuant(bits=b, mode="prod", seed=seed)
            errs.append(uq.scores(q, uq.encode(xs)) - xs @ q)
        e = np.concatenate(errs)
        bias, var_d = float(e.mean()), float(e.var() * d)
        se = float(np.std([er.mean() for er in errs]) / math.sqrt(n_seeds))
        print(f"     b={b}: bias={bias:+.5f} (±{3*se:.5f})  var·d={var_d:.3f}  paper≈{pv[b]}")
        check(f"b={b} unbiased", abs(bias) < 4 * se + 1e-4)
        check(f"b={b} variance ≈ paper", abs(var_d - pv[b]) / pv[b] < 0.15)

    print("\n3) scores() == decode-then-dot")
    for mode in ("mse", "prod"):
        uq = UniversalTurboQuant(bits=3, mode=mode)
        xs = rng.standard_normal((50, 3000))          # split into blocks
        qt = uq.encode(xs)
        qs = rng.standard_normal((4, 3000))
        s1 = uq.scores(qs, qt)
        s2 = qs @ uq.decode(qt).T
        check(f"{mode}", np.allclose(s1, s2, rtol=1e-4, atol=1e-3),
              f"(max diff {np.abs(s1 - s2).max():.2e})")

    print("\n4) Universality: shapes, dtypes, containers, dims, serialization")
    cases = {
        "python scalar": 3.75,
        "python list": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        "d=1 vectors": rng.standard_normal((100, 1)),
        "d=2 vectors": rng.standard_normal((100, 2)),
        "d=3 vectors": rng.standard_normal((100, 3)),
        "d=1000 (odd)": rng.standard_normal((20, 1000)),
        "d=5000 (auto-blocked)": rng.standard_normal((4, 5000)),
        "4-D tensor": rng.standard_normal((2, 3, 4, 64)).astype(np.float32),
        "float16": rng.standard_normal((10, 128)).astype(np.float16),
        "complex64": (rng.standard_normal((8, 32))
                      + 1j * rng.standard_normal((8, 32))).astype(np.complex64),
        "int32": rng.integers(-1000, 1000, (16, 64), dtype=np.int32),
        "uint8 image (blob)": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
        "bool mask": rng.random((32, 32)) > 0.5,
        "all zeros": np.zeros((5, 16)),
        "empty": np.zeros((0, 8)),
        "huge scale": rng.standard_normal((10, 64)) * 1e30,
    }
    for name, val in cases.items():
        axis = None if "blob" in name or "bool" in name else -1
        for b in (2, 4, 8):
            uq = UniversalTurboQuant(bits=b, axis=axis)
            qt = uq.encode(val)
            blob = qt.to_bytes()
            out = decompress(blob)
            ref = np.asarray(val)
            got = np.asarray(out)
            same = (type(out) is type(val) or isinstance(val, np.ndarray)) and \
                got.shape == ref.shape and got.dtype == ref.dtype
            denom = np.linalg.norm(ref.astype(np.complex128).ravel())
            rel = (np.linalg.norm((got.astype(np.complex128) - ref).ravel()) / denom
                   if denom > 0 else 0.0)
            if b == 8:
                good = same and (rel < 0.03 or ref.dtype.kind == "b")
                if ref.dtype.kind == "b":
                    good &= np.mean(got == ref) > 0.97
                check(name, good,
                      f"rel.err@8b={rel:.4f}  {qt.bits_per_element:.2f} bits/elem")
            elif not same:
                check(f"{name} @ {b} bits", False)

    uq = UniversalTurboQuant(bits=4, axis=1)
    t = rng.standard_normal((3, 50, 7))
    check("arbitrary axis (axis=1)",
          np.linalg.norm(uq.roundtrip(t) - t) / np.linalg.norm(t) < 0.12)

    try:
        import torch
        tt = torch.randn(4, 96, dtype=torch.bfloat16)
        out = UniversalTurboQuant(bits=6).roundtrip(tt)
        check("torch bf16 in -> torch bf16 out",
              isinstance(out, torch.Tensor) and out.dtype == torch.bfloat16)
    except ImportError:
        print("  [skip] torch not installed")

    print("\n5) Throughput")
    xs = rng.standard_normal((20000, 128)).astype(np.float32)
    uq = UniversalTurboQuant(bits=4)
    uq.encode(xs[:10])
    t0 = time.perf_counter(); qt = uq.encode(xs); t1 = time.perf_counter()
    uq.decode(qt); t2 = time.perf_counter()
    mb = xs.nbytes / 1e6
    print(f"     encode {mb / (t1 - t0):.0f} MB/s, decode {mb / (t2 - t1):.0f} MB/s, "
          f"{qt.compression_ratio:.1f}x smaller ({qt.bits_per_element:.2f} bits/elem)")

    print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


# ############################################################################
#  Part 2 of 4: The packer (formats, light AI, codecs, archive)
# ############################################################################

#!/usr/bin/env python3


MAGIC = b"TQZ\x01"
_FOOTER = struct.Struct("<QI4s")

TQ_BLOCK = 256                 # TurboQuant block length for tensors
TQ_CHUNK = 1 << 22             # elements per independently-coded chunk
LIT_MAX = 1 << 20              # literals above this get their own blob
SOLID_MAX = 64 << 20           # flush the shared literal stream past this
GENERIC_MIN = 32 << 10         # smaller unknown files are one literal
BLEND_BIG = 64 << 10           # .blend blocks this size or larger get their own blob
BLEND_SEG = 32 << 20           # small .blend payload bytes per segment (bounds restore memory)
BLEND_SEG_BLOCKS = 1 << 18     # ... and blocks per segment
BLEND_TINY_GROUP = 4096        # .blend type groups smaller than this share one stream
BLEND_REF_KEEP = 256 << 20     # most bytes of earlier .blend blocks a restore keeps for references
BLEND_REF_MIN_SAME = 0.2       # share of identical 4-byte words that makes a reference worth it
ZSTD_MIN_REBUILT = 0.9         # unwrap a .zst only if this share of it can be rebuilt exactly
WINDOW = 16 << 10              # light-AI window

_PROTECT = re.compile(
    r"(norm|ln_|ln\d|layernorm|rmsnorm|bias|scale|position|pos_emb|rotary|"
    r"inv_freq|alibi|mask|\.a_log|\.d$|logit_scale)")


# ════════════════════════════════════════════════════════════════════════════
#  Codecs and reversible filters
# ════════════════════════════════════════════════════════════════════════════

def _compress(codec: str, data: bytes, level: str) -> bytes:
    if codec == "store":
        return bytes(data)
    if codec == "zlib":
        return zlib.compress(data, 6 if level == "fast" else 9)
    if codec == "bz2":
        return bz2.compress(data, 9)
    if codec == "lzma":
        preset = {"fast": 1, "normal": 6, "max": 9 | lzma.PRESET_EXTREME}[level]
        return lzma.compress(data, preset=preset)
    if codec == "zstd":
        lv = {"fast": 3, "normal": 15, "max": 19}[level]
        return _zstd.ZstdCompressor(level=lv).compress(data)
    raise ValueError(codec)


def _decompress(codec: str, data: bytes, raw_len: int) -> bytes:
    if codec == "store":
        return bytes(data)
    if codec == "zlib":
        return zlib.decompress(data)
    if codec == "bz2":
        return bz2.decompress(data)
    if codec == "lzma":
        return lzma.decompress(data)
    if codec == "zstd":
        if _zstd is None:
            raise RuntimeError("this archive uses zstd — run: pip install zstandard")
        return _zstd.ZstdDecompressor().decompress(data, max_output_size=max(raw_len, 1))
    raise ValueError(f"unknown codec {codec}")


def _sample(data, cap: int, align: int = 1) -> bytes:
    """Up to `cap` bytes from 4 places; with `align`, pieces start on record
    boundaries so record-wise filters see whole records."""
    n = len(data)
    if n <= cap:
        return bytes(data)
    k, step = 4, cap // 4 // align * align or align
    return b"".join(bytes(data[i * (n - step) // (k - 1) // align * align:][:step]) for i in range(k))


def _f_shuffle(data: bytes, k: int, fwd: bool) -> bytes:
    m = len(data) // k * k
    a = np.frombuffer(data, np.uint8, m)
    a = a.reshape(-1, k).T if fwd else a.reshape(k, -1).T
    return a.tobytes() + data[m:]


def _f_delta(data: bytes, k: int, fwd: bool) -> bytes:
    dt = {1: np.uint8, 2: np.dtype("<u2"), 4: np.dtype("<u4"), 8: np.dtype("<u8")}[k]
    m = len(data) // k * k
    v = np.frombuffer(data, dt, m // k)
    if fwd:
        out = v.copy()
        out[1:] = v[1:] - v[:-1]
    else:
        out = np.cumsum(v, dtype=dt)
    return out.tobytes() + data[m:]


def _f_cols(data: bytes, arg: str, fwd: bool) -> bytes:
    cols, size = (int(t) for t in arg.split("."))
    rows = len(data) // (cols * size)
    m = rows * cols * size
    a = np.frombuffer(data, np.uint8, m)
    a = (a.reshape(rows, cols, size) if fwd else a.reshape(cols, rows, size)).transpose(1, 0, 2)
    return a.tobytes() + data[m:]


def _filter(data: bytes, chain: str, fwd: bool = True) -> bytes:
    if not chain:
        return bytes(data)
    ops = chain.split(",")
    for op in (ops if fwd else reversed(ops)):
        if op[0] == "s":
            data = _f_shuffle(bytes(data), int(op[1:]), fwd)
        elif op[0] == "d":
            data = _f_delta(bytes(data), int(op[1:]), fwd)
        elif op[0] == "c":
            data = _f_cols(bytes(data), op[1:], fwd)
        else:
            raise ValueError(f"unknown filter {op}")
    return data


def _isz(dt: str) -> int:
    return 2 if dt == "bf16" else np.dtype(dt).itemsize


def _chains(dt: str | None, hint: str, cols: int = 1) -> list[str]:
    if hint == "text":
        return [""]
    if dt is None:
        return ["", "d1", "s4"]
    k, kind = _isz(dt), ("f" if dt == "bf16" else np.dtype(dt).kind)
    if kind == "f":
        base = [f"s{k}", ""]
    elif kind in "iu" and k > 1:
        base = [f"d{k},s{k}", f"s{k}", ""]
    else:
        base = ["", "d1"]
    if cols > 1:
        base = [f"c{cols}.{k}" + ("," + c if c else "") for c in base] + base
    return base


def _to_float(b: bytes, dt: str) -> np.ndarray:
    if dt == "bf16":
        return (np.frombuffer(b, "<u2").astype(np.uint32) << 16).view(np.float32)
    npd = np.dtype(dt)
    return np.frombuffer(b, npd).astype(np.float64 if npd.itemsize == 8 else np.float32)


def _from_float(a: np.ndarray, dt: str) -> bytes:
    if dt == "bf16":
        f = np.clip(a, -3.38e38, 3.38e38).astype(np.float32)
        u = f.view(np.uint32).astype(np.uint64)
        u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        return u.astype("<u2").tobytes()
    npd = np.dtype(dt)
    if npd.kind == "f":
        fi = np.finfo(npd)
        return np.clip(a, -fi.max, fi.max).astype(npd).tobytes()
    ii = np.iinfo(npd)
    return np.clip(np.rint(a), ii.min, ii.max).astype(npd).tobytes()


@lru_cache(maxsize=None)
def _bits_for(target: float, d: int = TQ_BLOCK):
    """Smallest (fractional) bit-width whose expected relative MSE <= target²."""
    t2 = target * target
    e = [expected_mse(d, k) for k in range(9)]
    if e[8] > t2:
        return None
    for k in range(8):
        if e[k] <= t2:
            return float(k)
        if e[k + 1] <= t2:
            n_hi = math.ceil((e[k] - t2) / (e[k] - e[k + 1]) * d - 1e-9)
            return k + n_hi / d
    return 8.0


# ════════════════════════════════════════════════════════════════════════════
#  Light AI: tiny MLP that labels byte windows
# ════════════════════════════════════════════════════════════════════════════

CLASSES = ["text", "f32", "f16", "bf16", "pcm16", "compressed", "binary"]


def _ent(counts) -> float:
    c = counts[counts > 0]
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def _f32_ok(u):
    """float32 bit patterns -> (plausible mask, exponent field)."""
    e = (u >> 23) & 0xFF
    return ((e >= 104) & (e <= 150)) | ((u & 0x7FFFFFFF) == 0), e


def _h16_ok(u, bf: bool):
    """bfloat16 / float16 bit patterns -> (plausible mask, exponent field)."""
    if bf:
        e = (u >> 7) & 0xFF
        return ((e >= 104) & (e <= 150)) | ((u & 0x7FFF) == 0), e
    e = (u >> 10) & 0x1F
    return ((e >= 5) & (e <= 22)) | ((u & 0x7FFF) == 0), e


def _f32_stats(b: np.ndarray):
    best = (-1.0, 0, 1.0)
    for p in range(4):
        m = (b.size - p) // 4
        if m < 8:
            continue
        u = b[p:p + 4 * m].view("<u4")
        ok, e = _f32_ok(u)
        pl, ee = float(ok.mean()), _ent(np.bincount(e, minlength=256)) / 8
        if pl > best[0] + 1e-9 or (abs(pl - best[0]) <= 1e-9 and ee < best[2]):
            best = (pl, p, ee)
    return best


def _h16_stats(b: np.ndarray, bf: bool):
    best = (-1.0, 0, 1.0)
    for p in range(2):
        m = (b.size - p) // 2
        if m < 8:
            continue
        u = b[p:p + 2 * m].view("<u2")
        ok, e = _h16_ok(u, bf)
        ee = _ent(np.bincount(e, minlength=256 if bf else 32)) / (8 if bf else 5)
        pl = float(ok.mean())
        if pl > best[0] + 1e-9 or (abs(pl - best[0]) <= 1e-9 and ee < best[2]):
            best = (pl, p, ee)
    return best


def _pcm_stats(b: np.ndarray):
    best = (9.0, 0, 0.0)
    for p in range(2):
        m = (b.size - p) // 2
        if m < 8:
            continue
        x = b[p:p + 2 * m].view("<i2").astype(np.int32)
        ma = float(np.abs(x).mean()) + 1.0
        s = min(float(np.abs(np.diff(x)).mean()), float(np.abs(x[2:] - x[:-2]).mean())) / ma
        if s < best[0]:
            best = (s, p, math.log2(ma) / 15)
    return best


def features(win) -> np.ndarray:
    """23 cheap statistics of a byte window (the light AI's input)."""
    b = np.frombuffer(bytes(win), np.uint8) if not isinstance(win, np.ndarray) else win
    if b.size % 4 == 0 and b.size >= 64:
        return _features_fast(b)
    return _features_ref(b)


def _features_ref(b: np.ndarray) -> np.ndarray:
    """Reference implementation (any window size)."""
    n = b.size
    hist = np.bincount(b, minlength=256).astype(np.float64)
    h = hist / max(n, 1)
    printable = h[9] + h[10] + h[13] + h[32:127].sum()
    m4 = n // 4 * 4
    l4 = sorted(_ent(np.bincount(b[j:m4:4], minlength=256)) / 8 for j in range(4)) if m4 >= 32 else [0] * 4
    m2 = n // 2 * 2
    l2 = sorted(_ent(np.bincount(b[j:m2:2], minlength=256)) / 8 for j in range(2)) if m2 >= 16 else [0] * 2
    f32p, _, f32e = _f32_stats(b)
    f16p, _, f16e = _h16_stats(b, False)
    bfp, _, bfe = _h16_stats(b, True)
    pcs, _, pca = _pcm_stats(b)
    bi = b.astype(np.int16)
    bd = float(np.abs(np.diff(bi)).mean()) / 85.0 if n > 1 else 0.0
    rep = float((b[1:] == b[:-1]).mean()) if n > 1 else 0.0
    return np.array([
        _ent(hist) / 8, printable, h[0], h[128:].sum(), h[10] + h[32],
        *l4, *l2, f32p, f32e, f16p, f16e, bfp, bfe,
        min(pcs, 3.0) / 3.0, pca, bd, rep, h[255], math.log2(max(n, 2)) / 16,
    ], dtype=np.float64)


N_FEATURES = 23


_LANE_OFF: dict = {}


def _lane_off(n: int) -> np.ndarray:
    """(i mod 4) * 256 for i < n, so one bincount yields four lane histograms."""
    if n not in _LANE_OFF:
        _LANE_OFF[n] = ((np.arange(n) & 3) << 8).astype(np.uint16)
    return _LANE_OFF[n]


def _best(pl, ee):
    """Phase choice used by the stats helpers: highest plausibility, ties -> lower entropy."""
    best = (-1.0, 0, 1.0)
    for p in range(len(ee)):
        v, x = float(pl[p]), ee[p]
        if v > best[0] + 1e-9 or (abs(v - best[0]) <= 1e-9 and x < best[2]):
            best = (v, p, x)
    return best


def _features_fast(b: np.ndarray) -> np.ndarray:
    """features() for windows with len % 4 == 0 (all full windows).

    The per-phase float32/float16/bfloat16 checks only need histograms of
    exponent fields, and every one of those is a lane of two byte-position
    histograms. So two bincounts replace eleven, with identical integer counts
    and therefore bit-identical features."""
    n = b.size
    off = _lane_off(n)
    lane = np.bincount(b + off, minlength=1024).reshape(4, 256)        # byte value per lane
    hist = lane.sum(0).astype(np.float64)
    h = hist / n
    l4 = sorted(_ent(lane[j]) / 8 for j in range(4))
    l2 = sorted(_ent(lane[j] + lane[j + 2]) / 8 for j in range(2))
    # key[q] = exponent byte of a float32/bf16 whose top byte sits at position q
    key = ((b[1:] & 0x7F) << 1) | (b[:-1] >> 7)
    K = np.bincount(key + off[1:], minlength=1024).reshape(4, 256)
    zb = b == 0
    z7 = (b & 0x7F) == 0
    zw32 = z7[3:] & zb[2:-1] & zb[1:-2] & zb[:-3]                   # word ending at q = i + 3
    zw16 = z7[1:] & zb[:-1]                                           # half ending at q = i + 1
    pl, ee = [], []
    for p in range(4):                                                # float32 phases
        L = (p + 3) & 3
        E = K[L].copy()
        if p >= 2:
            E[key[p - 2]] -= 1                                        # partial word at the start
        m = (n - p) // 4
        pl.append((int(E[104:151].sum()) + int(zw32[(L - 3) & 3::4].sum())) / m)
        ee.append(_ent(E) / 8)
    f32p, _, f32e = _best(pl, ee)
    z16 = (int(zw16[0::2].sum()), int(zw16[1::2].sum()))
    pl, ee, plb, eeb = [], [], [], []
    for p in range(2):                                                # 16-bit phases
        m = (n - p) // 2
        top = lane[1] + lane[3] if p == 0 else lane[0] + lane[2]
        if p == 1:
            top = top.copy()
            top[b[0]] -= 1
        g = top.reshape(64, 4).sum(1)
        e16 = g[:32] + g[32:]                                         # (top >> 2) & 0x1F
        pl.append((int(e16[5:23].sum()) + z16[p]) / m)
        ee.append(_ent(e16) / 5)
        Eb = K[1] + K[3] if p == 0 else K[0] + K[2]
        plb.append((int(Eb[104:151].sum()) + z16[p]) / m)
        eeb.append(_ent(Eb) / 8)
    f16p, _, f16e = _best(pl, ee)
    bfp, _, bfe = _best(plb, eeb)
    pcs, _, pca = _pcm_stats(b)
    bi = b.astype(np.int16)
    bd = float(np.abs(np.diff(bi)).mean()) / 85.0
    rep = float((b[1:] == b[:-1]).mean())
    printable = h[9] + h[10] + h[13] + h[32:127].sum()
    return np.array([
        _ent(hist) / 8, printable, h[0], h[128:].sum(), h[10] + h[32],
        *l4, *l2, f32p, f32e, f16p, f16e, bfp, bfe,
        min(pcs, 3.0) / 3.0, pca, bd, rep, h[255], math.log2(max(n, 2)) / 16,
    ], dtype=np.float64)


def window_features(d, starts, bounds) -> np.ndarray:
    return np.array([features(np.frombuffer(d, np.uint8, b - a, a)) for a, b in zip(starts, bounds)])


def segment(d, ai: "LightAI"):
    """Label 16 KB windows with the light AI and merge them into typed runs."""
    n = len(d)
    starts = list(range(0, n, WINDOW))
    if len(starts) > 1 and n - starts[-1] < 1024:
        starts.pop()
    bounds = starts[1:] + [n]
    lab, prob, _ = ai.predict(window_features(d, starts, bounds))
    lab = lab.copy()
    for i in range(1, len(lab) - 1):
        if lab[i - 1] == lab[i + 1] != lab[i] and prob[i] < 0.9:
            lab[i] = lab[i - 1]
    runs = []
    for a, b, l, p in zip(starts, bounds, lab, prob):
        if runs and runs[-1][2] == l:
            runs[-1][1] = b
            runs[-1][3].append(p)
        else:
            runs.append([a, b, l, [p]])
    return [(a, b, CLASSES[l], float(np.min(ps))) for a, b, l, ps in runs]

# Trained weights (float32 npz, base64). Regenerate: python optima.py train-ai
_AI_B64 = (
    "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"
)  # @@AI_WEIGHTS@@


class LightAI:
    def __init__(self, w: dict):
        self.w = {k: np.asarray(v, dtype=np.float64) for k, v in w.items()}

    @classmethod
    def load(cls, path: str | None = None) -> "LightAI":
        if path:
            return cls(dict(np.load(path)))
        if _AI_B64:
            return cls(dict(np.load(io.BytesIO(base64.b64decode(_AI_B64)))))
        global _FALLBACK_AI
        if _FALLBACK_AI is None:
            print("optima: no embedded AI weights, training a quick model…", file=sys.stderr)
            _FALLBACK_AI = cls(train_light_ai(per_class=300, verbose=False)[0])
        return _FALLBACK_AI

    def predict(self, feats: np.ndarray):
        w = self.w
        x = (np.atleast_2d(feats) - w["mu"]) / w["sd"]
        hdn = np.maximum(x @ w["W1"] + w["b1"], 0.0)
        z = hdn @ w["W2"] + w["b2"]
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return p.argmax(1), p.max(1), p


_FALLBACK_AI = None


# ── training data (synthetic + whatever real files the machine has) ─────────

def _gen_floats(rng, n: int) -> np.ndarray:
    kind = int(rng.integers(0, 9))
    scale = 10 ** rng.uniform(-3, 2.5)
    if kind == 0:
        x = rng.standard_normal(n) * scale
    elif kind == 1:
        x = rng.uniform(-1, 1, n) * scale + rng.uniform(-1, 1) * scale
    elif kind == 2:
        x = rng.standard_t(3, n) * scale
    elif kind == 3:
        x = rng.standard_normal(n) * scale
        x[rng.random(n) < rng.uniform(0.1, 0.7)] = 0
    elif kind == 4:
        x = np.cumsum(rng.standard_normal(n)) * scale * 0.05
    elif kind == 5:
        t = np.arange(n)
        x = sum(rng.uniform(0.1, 1) * np.sin(t * rng.uniform(0.001, 0.3) + rng.uniform(0, 6))
                for _ in range(int(rng.integers(1, 5))))
        x = x * rng.uniform(0.05, 0.5) + rng.standard_normal(n) * 0.01
    elif kind == 6:
        m = n // 8 + 1
        pos = rng.uniform(-1, 1, (m, 3)) * scale * 10
        nrm = rng.standard_normal((m, 3))
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        x = np.hstack([pos, nrm, rng.random((m, 2))]).ravel()[:n]
    elif kind == 7:
        x = np.round(rng.standard_normal(n) * 8) / 4 * scale
    else:
        m = n // 16 + 1
        x = np.tile(np.eye(4).ravel(), m)[:n] * scale + rng.standard_normal(n) * scale * 0.1
    return x


def _gen_pcm(rng, n: int) -> bytes:
    kind = int(rng.integers(0, 4))
    amp = 10 ** rng.uniform(2.0, 4.3)
    t = np.arange(n)
    if kind == 0:
        x = sum(np.sin(t * rng.uniform(0.002, 0.2) + rng.uniform(0, 6)) * rng.uniform(0.2, 1)
                for _ in range(int(rng.integers(1, 6))))
        x = x + rng.standard_normal(n) * 0.02
    elif kind == 1:
        a, x = rng.uniform(0.9, 0.999), rng.standard_normal(n)
        for i in range(1, n):
            x[i] += a * x[i - 1]
        x /= np.abs(x).max() + 1e-9
    elif kind == 2:
        m = n // 2 + 1
        left = np.sin(np.arange(m) * rng.uniform(0.01, 0.1)) + rng.standard_normal(m) * 0.05
        right = 0.8 * left + rng.standard_normal(m) * 0.05
        x = np.stack([left, right], 1).ravel()[:n]
    else:
        env = np.abs(np.sin(t * rng.uniform(0.0005, 0.003)))
        x = np.sin(t * rng.uniform(0.02, 0.1)) * env + rng.standard_normal(n) * 0.03 * env
    x = x / (np.abs(x).max() + 1e-9) * amp
    return np.clip(x, -32768, 32767).astype("<i2").tobytes()


def _synthetic_pools(rng):
    import random as _r
    pr = _r.Random(int(rng.integers(1 << 30)))
    words = ("the of and to in is you that it he was for on are as with his they at be "
             "this from have or by one had not but what all were when we there can an your "
             "which their said if do will each about how up out them then she many some "
             "player enemy health mana level texture mesh shader model weight layer tensor "
             "function return value index vertex normal color light shadow sound music").split()

    def prose():
        return " ".join(pr.choice(words) for _ in range(pr.randint(200, 3000))).capitalize() + "."

    def js():
        def obj(d):
            if d > 3 or pr.random() < 0.3:
                return pr.choice([pr.random() * 100, pr.randint(0, 9999), pr.choice(words), True, None])
            return {pr.choice(words) + str(pr.randint(0, 99)): obj(d + 1) for _ in range(pr.randint(1, 6))}
        return json.dumps([obj(0) for _ in range(pr.randint(5, 60))], indent=pr.choice([None, 2]))

    def csv():
        return "\n".join(",".join(f"{pr.gauss(0, 50):.4f}" for _ in range(6)) for _ in range(pr.randint(50, 800)))

    def obj_mesh():
        lines = [f"v {pr.uniform(-9, 9):.6f} {pr.uniform(-9, 9):.6f} {pr.uniform(-9, 9):.6f}" for _ in range(300)]
        lines += [f"vt {pr.random():.6f} {pr.random():.6f}" for _ in range(300)]
        lines += [f"f {pr.randint(1, 300)}/{pr.randint(1, 300)} {pr.randint(1, 300)}/{pr.randint(1, 300)} "
                  f"{pr.randint(1, 300)}/{pr.randint(1, 300)}" for _ in range(300)]
        return "\n".join(lines)

    def xml():
        return "<root>" + "".join(f'<item id="{i}" name="{pr.choice(words)}">{pr.random():.3f}</item>\n'
                                  for i in range(pr.randint(20, 400))) + "</root>"

    def shader():
        return "\n".join(f"uniform vec{pr.randint(2, 4)} u_{pr.choice(words)};\n"
                         f"float f_{i}(vec3 p) {{ return dot(p, vec3({pr.random():.3f}, {pr.random():.3f}, 1.0)); }}"
                         for i in range(pr.randint(10, 80)))

    def uni():
        return "".join(chr(pr.choice([pr.randint(0x400, 0x4FF), pr.randint(0x4E00, 0x62FF),
                                      pr.randint(0x3040, 0x30FF), pr.randint(32, 126)]))
                       for _ in range(pr.randint(500, 4000)))

    text = [g().encode("utf-8") for g in (prose, js, csv, obj_mesh, xml, shader, uni) for _ in range(6)]
    text += [base64.b64encode(rng.bytes(6000)) for _ in range(4)]

    comp = [rng.bytes(40000) for _ in range(4)]
    for t in text[:20]:
        comp.append(zlib.compress(t * 3, 9))
        comp.append(lzma.compress(t * 3))
        comp.append(bz2.compress(t * 3))
    for _ in range(6):
        comp.append(zlib.compress(_gen_floats(rng, 20000).astype("<f4").tobytes(), 6))
    try:
        from PIL import Image
        for _ in range(6):
            yy, xx = np.mgrid[0:256, 0:256]
            img = np.stack([(xx + rng.integers(0, 255)) % 256, (yy * 2) % 256,
                            ((xx ^ yy) + rng.integers(0, 50, (256, 256))) % 256], -1).astype(np.uint8)
            for fmt in ("PNG", "JPEG"):
                bio = io.BytesIO()
                Image.fromarray(img).save(bio, fmt)
                comp.append(bio.getvalue())
    except Exception:
        pass

    binary = []
    for _ in range(6):
        m = int(rng.integers(3000, 20000))
        idx = (np.arange(m) // 3 + rng.integers(-60, 60, m)).clip(0)
        binary.append(idx.astype(rng.choice(["<u2", "<u4"])).tobytes())
        binary.append(rng.integers(0, int(rng.integers(10, 100000)), m).astype("<i8").tobytes())
        yy, xx = np.mgrid[0:128, 0:128]
        ch = int(rng.choice([3, 4]))
        img = (np.stack([xx * 2, yy * 2, (xx + yy)] + [np.full_like(xx, 255)] * (ch - 3), -1)
               + rng.integers(0, 12, (128, 128, ch))) % 256
        binary.append(img.astype(np.uint8).tobytes())
        rec = np.zeros(m // 4, dtype=[("id", "<i4"), ("x", "<f4"), ("name", "S12"),
                                       ("flags", "<u2"), ("kind", "<u2")])
        rec["id"] = np.arange(rec.size)
        rec["x"] = rng.standard_normal(rec.size)
        rec["name"] = [pr.choice(words).encode() for _ in range(rec.size)]
        rec["flags"] = rng.integers(0, 8, rec.size)
        binary.append(rec.tobytes())
        sp = np.zeros(m, np.uint8)
        sp[rng.random(m) < 0.1] = rng.integers(1, 255, int((rng.random(m) < 0.1).sum()) or 1)[0]
        binary.append(sp.tobytes())
    import marshal
    for mod in (json, zipfile, argparse, ast, pickletools):
        try:
            binary.append(marshal.dumps(compile(open(mod.__file__).read(), mod.__file__, "exec")))
        except Exception:
            pass
    return text, comp, binary


def _real_pools(limit: int = 60):
    def take(pattern_list, minsize):
        out = []
        for pat in pattern_list:
            for p in sorted(glob.glob(pat))[:limit]:
                try:
                    if os.path.isfile(p) and os.path.getsize(p) >= minsize:
                        with open(p, "rb") as fh:
                            out.append(fh.read(400_000))
                except OSError:
                    pass
        return out
    stdlib = os.path.dirname(json.__path__[0])
    text = take([os.path.join(stdlib, "*.py"), "/usr/share/common-licenses/*",
                 "/usr/share/doc/*/copyright"], 4096)
    binary = take(["/usr/lib/x86_64-linux-gnu/*.so*", "/usr/lib/*/*.so*", "/usr/bin/*"], 32768)
    comp = take(["/usr/share/doc/*/*.gz", "/usr/share/man/man1/*.gz"], 4096)
    return text, comp, binary


def _window_from(rng, pool, size):
    item = pool[int(rng.integers(len(pool)))]
    while len(item) < size + 8:
        item = item + pool[int(rng.integers(len(pool)))]
    o = int(rng.integers(0, len(item) - size))
    return item[o:o + size]


def _make_dataset(rng, per_class: int, pools):
    text, comp, binary = pools
    sizes = np.array([1024, 2048, 4096, 8192, 16384])
    probs = np.array([0.1, 0.1, 0.15, 0.15, 0.5])
    X, y = [], []
    for ci, cls in enumerate(CLASSES):
        for _ in range(per_class):
            size = int(rng.choice(sizes, p=probs))
            off = int(rng.integers(0, 4))
            if cls == "f32":
                raw = _gen_floats(rng, size // 4 + 2).astype("<f4").tobytes()
            elif cls == "f16":
                raw = np.clip(_gen_floats(rng, size // 2 + 2), -6e4, 6e4).astype("<f2").tobytes()
            elif cls == "bf16":
                raw = (_gen_floats(rng, size // 2 + 2).astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
            elif cls == "pcm16":
                raw = _gen_pcm(rng, size // 2 + 2)
            elif cls == "text":
                raw, off = _window_from(rng, text, size), 0
            elif cls == "compressed":
                raw, off = _window_from(rng, comp, size), 0
            else:
                raw, off = _window_from(rng, binary, size), 0
            X.append(features(raw[off:off + size]))
            y.append(ci)
    return np.array(X), np.array(y)


def train_light_ai(seed: int = 0, per_class: int = 1200, hidden: int = 48,
                   steps: int = 1500, verbose: bool = True):
    """Train the window classifier. Returns (weights, validation_accuracy)."""
    rng = np.random.default_rng(seed)
    st, sc, sb = _synthetic_pools(rng)
    rt, rc, rb = _real_pools()
    pools = (st + rt, sc + rc, sb + rb)
    if verbose:
        print(f"pools: text={len(pools[0])} compressed={len(pools[1])} binary={len(pools[2])}")
    t0 = time.time()
    X, y = _make_dataset(rng, per_class, pools)
    Xv, yv = _make_dataset(np.random.default_rng(seed + 1), max(per_class // 3, 50), pools)
    if verbose:
        print(f"features: {len(X)} train / {len(Xv)} val windows in {time.time() - t0:.1f}s")
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    C, D = len(CLASSES), X.shape[1]
    W1 = rng.normal(0, math.sqrt(2 / D), (D, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(1 / hidden), (hidden, C))
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.eye(C)[y]
    lr, wd = 0.01, 1e-4
    for t in range(1, steps + 1):
        hdn = np.maximum(Xn @ W1 + b1, 0)
        z = hdn @ W2 + b2
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        g = (p - Y) / len(Xn)
        gW2, gb2 = hdn.T @ g + wd * W2, g.sum(0)
        gh = (g @ W2.T) * (hdn > 0)
        gW1, gb1 = Xn.T @ gh + wd * W1, gh.sum(0)
        for i, gr in enumerate([gW1, gb1, gW2, gb2]):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if t == int(steps * 0.7):
            lr *= 0.3
    w = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "mu": mu, "sd": sd}
    pred = LightAI(w).predict(Xv)[0]
    acc = float((pred == yv).mean())
    if verbose:
        print(f"validation accuracy: {acc:.3f}")
        cm = np.zeros((C, C), int)
        for a, b in zip(yv, pred):
            cm[a, b] += 1
        print("confusion (rows=true):", " ".join(f"{c[:5]:>6}" for c in CLASSES))
        for i, c in enumerate(CLASSES):
            print(f"  {c:>10} " + " ".join(f"{k:>6}" for k in cm[i]))
    return {k: np.asarray(val, np.float32) for k, val in w.items()}, acc


# ════════════════════════════════════════════════════════════════════════════
#  Format parsers
# ════════════════════════════════════════════════════════════════════════════

class _Fallback(Exception):
    pass


def _detect(data, name: str) -> str:
    head = bytes(data[:16])
    if head[:7] == b"BLENDER":
        return "blend"
    if head[:4] == b"\x28\xb5\x2f\xfd":
        return "zstd"
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:6] == b"\x93NUMPY":
        return "npy"
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head[:4] == b"glTF":
        return "glb"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if len(data) >= 10:
        hl = struct.unpack("<Q", head[:8])[0]
        if 2 <= hl <= (100 << 20) and 8 + hl <= len(data) and head[8:9] == b"{":
            return "safetensors"
    return "generic"


_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                10: "<Q", 11: "<q", 12: "<d"}
_GGUF_FLOAT = {0: "<f4", 1: "<f2", 30: "bf16", 28: "<f8"}


def _gguf_layout(d):
    o = 4

    def u(fmt):
        nonlocal o
        s = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, d, o)[0]
        o += s
        return v

    def rstr():
        nonlocal o
        n = u("<Q")
        s = bytes(d[o:o + n])
        o += n
        return s

    def rval(t):
        nonlocal o
        if t in _GGUF_SCALAR:
            return u(_GGUF_SCALAR[t])
        if t == 8:
            return rstr()
        if t == 9:
            et, cnt = u("<I"), u("<Q")
            if et in _GGUF_SCALAR:
                o += cnt * struct.calcsize(_GGUF_SCALAR[et])
            else:
                for _ in range(cnt):
                    rval(et)
            return None
        raise _Fallback(f"gguf value type {t}")

    ver = u("<I")
    if ver not in (2, 3):
        raise _Fallback("gguf version")
    nt, nkv = u("<Q"), u("<Q")
    align = 32
    for _ in range(nkv):
        key, t = rstr(), u("<I")
        val = rval(t)
        if key == b"general.alignment" and isinstance(val, int):
            align = val
    tensors = []
    for _ in range(nt):
        name = rstr().decode("utf-8", "replace")
        nd = u("<I")
        dims = [u("<Q") for _ in range(nd)]
        typ, off = u("<I"), u("<Q")
        tensors.append((off, name, dims, typ))
    start = -(-o // align) * align
    return start, sorted(tensors)


def _torch_storage_dtypes(pkl: bytes) -> dict:
    """Map storage key -> dtype by reading (never executing) a torch pickle."""
    table = {"FloatStorage": "<f4", "HalfStorage": "<f2", "BFloat16Storage": "bf16",
             "DoubleStorage": "<f8", "LongStorage": "<i8", "IntStorage": "<i4",
             "ShortStorage": "<i2", "ByteStorage": "|u1", "CharStorage": "|i1",
             "BoolStorage": "|b1", "ComplexFloatStorage": "<f4", "ComplexDoubleStorage": "<f8"}
    memo, out, last, pending, strs = {}, {}, None, None, []
    try:
        for op, arg, _ in pickletools.genops(pkl):
            nm = op.name
            val = None
            if nm == "GLOBAL":
                val = ("G", arg)
            elif nm == "STACK_GLOBAL" and len(strs) >= 2:
                val = ("G", f"{strs[-2]} {strs[-1]}")
            elif nm in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE", "BINUNICODE8",
                        "SHORT_BINSTRING", "BINSTRING", "STRING"):
                val = ("S", arg if isinstance(arg, str) else str(arg))
                strs.append(val[1])
            elif nm in ("BINGET", "LONG_BINGET", "GET"):
                val = memo.get(arg)
            elif nm in ("BINPUT", "LONG_BINPUT", "PUT"):
                memo[arg] = last
                continue
            elif nm == "MEMOIZE":
                memo[len(memo)] = last
                continue
            last = val
            if val is None:
                continue
            if val[0] == "G":
                mod, _, cls = val[1].partition(" ")
                if mod == "torch" and cls in table:
                    pending = table[cls]
            elif val[0] == "S" and pending is not None and val[1] != "storage":
                out[val[1]] = pending
                pending = None
    except Exception:
        pass
    return out


# ════════════════════════════════════════════════════════════════════════════
#  Packer
# ════════════════════════════════════════════════════════════════════════════

class Options:
    def __init__(self, quality=0.03, lossless=False, aggressive=False, level="normal",
                 portable=False, min_elems=16384, ai_weights=None, verbose=True, threads=0,
                 progress=None):
        if not 0 < quality <= 0.5:
            raise ValueError("quality must be in (0, 0.5]")
        self.quality, self.lossless, self.aggressive = quality, lossless, aggressive
        self.level, self.min_elems, self.ai_weights, self.verbose = level, min_elems, ai_weights, verbose
        zs = _zstd is not None and not portable
        self.codecs = {"fast": ["zstd"] if zs else ["zlib"],
                       "normal": (["zstd", "lzma", "bz2"] if zs else ["lzma", "bz2", "zlib"]),
                       "max": (["zstd", "lzma", "bz2", "zlib"] if zs else ["lzma", "bz2", "zlib"])}[level]
        self.fast_codec = ("zstd" if zs else "zlib")
        # worker threads for compression/quantization (0 = one per CPU core).
        # Output is byte-identical for any value; 1 = everything inline.
        self.threads = max(1, int(threads) or min(os.cpu_count() or 1, 8))
        # optional callback(done_files, total_files, current_path) for interfaces
        self.progress = progress


class _JobError(Exception):
    """A background compression job failed (never turned into a format fallback)."""


_MAX_PENDING = 768 << 20       # bytes held by queued background jobs


# Blender .blend files ─────────────────────────────────────────────────────────
# A .blend is a file header followed by blocks, each a small block header
# (code, type index, length, count, old address) and a payload, ending with an
# 'ENDB' block. Three block-header layouts exist: 4- and 8-byte pointers
# (Blender up to 4.x) and the 64-bit 'large' header of Blender 5.0+. The
# allowed layouts are fixed here, so an archive's index can only name one.
_BLEND_BH = {fmt: (struct.Struct(fmt), li, si) for fmt, li, si in (
    ("<4siIii", 1, 3), (">4siIii", 1, 3), ("<4siQii", 1, 3), (">4siQii", 1, 3), ("<4siQqq", 3, 1))}
_BLEND_ROUTE_BIG = 0xFFFFFFFF
_COMPRESSED_MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"PK\x03\x04", b"\x28\xb5\x2f\xfd", b"\x1f\x8b",
                     b"OggS", b"fLaC", b"ID3", b"GIF8", b"RIFF")


def _blend_layout(head: bytes):
    """(file header length, block-header format) from a .blend's first 17 bytes."""
    if head[:7] != b"BLENDER":
        raise _Fallback("not a .blend")
    if head[7:9].isdigit():                    # 'BLENDER17-01v0503': Blender 5.0+
        if head[7:9] != b"17" or head[9:13] != b"-01v" or not head[13:17].isdigit():
            raise _Fallback("unknown .blend header version")
        return 17, "<4siQqq"
    ptr = {b"_": "I", b"-": "Q"}.get(head[7:8])
    end = {b"v": "<", b"V": ">"}.get(head[8:9])
    if not ptr or not end or not head[9:12].isdigit():
        raise _Fallback("unknown .blend header")
    return 12, f"{end}4si{ptr}ii"


def _blend_scan(d):
    """Walk every block of a .blend: (header length, block-header format,
    [(offset, code, type index, length, count)], end of the ENDB block)."""
    hl, fmt = _blend_layout(bytes(d[:17]))
    st, li, si = _BLEND_BH[fmt]
    hs, n, o, blocks = st.size, len(d), hl, []
    unpack, append = st.unpack_from, blocks.append
    while True:
        if o + hs > n:
            raise _Fallback("truncated .blend (no ENDB block)")
        t = unpack(d, o)
        ln = t[li]
        if ln < 0 or o + hs + ln > n:
            raise _Fallback("damaged .blend block")
        append((o, t[0], t[si], ln, t[4]))
        o += hs + ln
        if t[0] == b"ENDB":
            return hl, fmt, blocks, o


# zstd frames (RFC 8878) ───────────────────────────────────────────────────────
def _same_words(d, a: int, b: int, n: int) -> float:
    """Share of identical 4-byte words between d[a:a+n] and d[b:b+n], from 64
    evenly spread 4 KB windows."""
    w = 4096
    if n < w:
        return 0.0
    offs = np.linspace(0, n - w, 64).astype(np.int64) // 4 * 4
    x = np.frombuffer(b"".join(bytes(d[a + o:a + o + w]) for o in offs), "<u4")
    y = np.frombuffer(b"".join(bytes(d[b + o:b + o + w]) for o in offs), "<u4")
    return float((x == y).mean())


def _zstd_frames(d) -> list:
    """[(kind, offset, length)] for every frame of a zstd file: 'z' a zstd frame,
    's' a skippable frame (e.g. the seek table Blender appends). Walks frame and
    block headers only; raises _Fallback on anything unexpected."""
    o, n, out = 0, len(d), []
    while o < n:
        if o + 8 > n:
            raise _Fallback("truncated zstd file")
        magic = struct.unpack_from("<I", d, o)[0]
        if magic & 0xFFFFFFF0 == 0x184D2A50:
            ln, kind = 8 + struct.unpack_from("<I", d, o + 4)[0], "s"
        elif magic == 0xFD2FB528:
            fhd = d[o + 4]
            if fhd & 0x03 or fhd & 0x08:       # dictionary ids, reserved bit
                raise _Fallback("zstd frame needs a dictionary")
            single = (fhd >> 5) & 1
            p = o + 5 + (0 if single else 1) + (1 if single else 0, 2, 4, 8)[fhd >> 6]
            while True:
                if p + 3 > n:
                    raise _Fallback("truncated zstd frame")
                bh = d[p] | d[p + 1] << 8 | d[p + 2] << 16
                btype = (bh >> 1) & 3
                if btype == 3:
                    raise _Fallback("bad zstd block")
                p += 3 + (1 if btype == 1 else bh >> 3)
                if bh & 1:
                    break
            ln, kind = p + (4 if (fhd >> 2) & 1 else 0) - o, "z"
        else:
            raise _Fallback("not a zstd frame")
        if o + ln > n:
            raise _Fallback("truncated zstd frame")
        out.append((kind, o, ln))
        o += ln
    return out


def _zstd_settings(frame) -> tuple:
    """(has checksum, has content size) from a zstd frame header."""
    fhd = frame[4]
    single = (fhd >> 5) & 1
    return bool((fhd >> 2) & 1), bool(fhd >> 6 or single)


def _zstd_redo(level: int, checksum: bool, size: bool, raw) -> bytes:
    """Compress one frame the way the original was (a fresh context each call:
    contexts aren't thread-safe, and their state must not leak between frames)."""
    return _zstd.ZstdCompressor(level=level, write_checksum=checksum, write_content_size=size,
                                threads=0).compress(raw)


def _fhash(b) -> bytes:
    return hashlib.blake2b(b, digest_size=8).digest()


_FRAME = struct.Struct("<BQ8s")     # kind (0 rebuilt, 1 stored), inner bytes, fingerprint


class _RebuildError(RuntimeError):
    pass


class Packer:
    """Builds blobs. Each blob is computed by a pure job (filters, codec trials,
    TurboQuant) that may run on a worker thread; results are written strictly in
    blob-id order, so the archive is byte-identical for any number of threads."""

    def __init__(self, fh, opts: Options):
        self.fh, self.o = fh, opts
        self.blobs: list[dict] = []
        self.streams: list[int] = []
        self.solid = bytearray()
        self.ai = LightAI.load(opts.ai_weights)
        self.pool = ThreadPoolExecutor(opts.threads) if opts.threads > 1 else None
        # codec trials run here (never waits on anything -> no deadlock with self.pool)
        self.trials = ThreadPoolExecutor(opts.threads) if opts.threads > 1 else None
        self.pending: deque = deque()
        self.pending_bytes = 0
        self._exact_only = 0                   # >0 while planning data that must restore exactly
        fh.write(MAGIC)

    # ── ordered job pipeline ──────────────────────────────────────────────
    def _submit(self, job, cost: int) -> int:
        """Reserve the next blob id for job() -> (stored, codec, chain, raw_len)."""
        idx = len(self.blobs)
        self.blobs.append({})
        if self.pool is None:
            try:
                res = job()
            except Exception as e:      # same behaviour as the threaded path
                raise _JobError(f"job failed: {e!r}") from e
            self._store(idx, res)
            return idx
        self.pending.append((idx, self.pool.submit(job), cost))
        self.pending_bytes += cost
        self.drain(wait=False)
        return idx

    def _store(self, idx, res):
        stored, codec, chain, raw_len = res
        off = self.fh.tell()
        self.fh.write(stored)
        self.blobs[idx] = {"o": off, "n": len(stored), "c": codec, "f": chain, "r": raw_len}

    def drain(self, wait: bool = True):
        """Write finished jobs in order. wait=False only blocks while over budget."""
        while self.pending:
            idx, fut, cost = self.pending[0]
            busy = self.pending_bytes > _MAX_PENDING or len(self.pending) > 4 * self.o.threads
            if not wait and not busy and not fut.done():
                return
            try:
                res = fut.result()
            except Exception as e:
                raise _JobError(f"background job failed: {e!r}") from e
            self.pending.popleft()
            self.pending_bytes -= cost
            self._store(idx, res)

    def close(self):
        self.drain()
        for pool in (self.pool, self.trials):
            if pool is not None:
                pool.shutdown()

    def _try_all(self, cands, data) -> list:
        """Compress data with every candidate codec (concurrently when possible)."""
        if self.trials is None or len(cands) < 2:
            return [_compress(c, data, self.o.level) for c in cands]
        futs = [self.trials.submit(_compress, c, data, self.o.level) for c in cands]
        return [f.result() for f in futs]

    def _encode(self, data: bytes):
        """Compress with the best codec for this data. Returns (codec, stored)."""
        n = len(data)
        if n == 0:
            return "store", b""
        cands = list(self.o.codecs)
        if n > (32 << 20) and self.o.level == "normal":
            cands = [cands[0]]
        if n <= (1 << 20):
            best = ("store", bytes(data))
            for c, s in zip(cands, self._try_all(cands, data)):
                if len(s) < len(best[1]):
                    best = (c, s)
            return best
        smp = _sample(data, 1 << 20)
        sizes = {c: len(z) for c, z in zip(cands, self._try_all(cands, smp))}
        c = min(sizes, key=sizes.get)
        if sizes[c] >= 0.98 * len(smp):
            return "store", bytes(data)
        return c, _compress(c, data, self.o.level)

    def checkpoint(self):
        return len(self.blobs), len(self.solid)

    def rollback(self, cp):
        nb, ns = cp
        self.drain()
        if len(self.blobs) > nb:
            self.fh.seek(self.blobs[nb]["o"])
            self.fh.truncate()
            del self.blobs[nb:]
        del self.solid[ns:]

    def flush_solid(self):
        if self.solid:
            data = bytes(self.solid)
            self.solid = bytearray()

            def job():
                c, st = self._encode(data)
                return st, c, "", len(data)
            self.streams.append(self._submit(job, len(data)))

    # ── part builders ─────────────────────────────────────────────────────
    def lit(self, parts: list, data, hint: str = "binary"):
        n = len(data)
        if n == 0:
            return
        if n > LIT_MAX:
            parts.append({"k": "blob", "b": self.lossless_blob(data, hint)})
            return
        s, o = len(self.streams), len(self.solid)
        self.solid += data
        if parts and parts[-1]["k"] == "lit" and parts[-1]["s"] == s and \
                parts[-1]["o"] + parts[-1]["n"] == o:
            parts[-1]["n"] += n
        else:
            parts.append({"k": "lit", "s": s, "o": o, "n": n})

    def _choose_chain(self, data, chains, align: int = 1):
        if len(chains) == 1:
            return chains[0], None
        smp = _sample(data, 1 << 19, align)
        best = None
        for ch in chains:
            sz = len(_compress(self.o.fast_codec, _filter(smp, ch), "fast"))
            if best is None or sz < best[1]:
                best = (ch, sz)
        return best[0], best[1] / max(len(smp), 1)

    def lossless_blob(self, data, hint="binary", dt=None, cols=1, chain=None, cands=None, align=1) -> int:
        data = bytes(data)                     # own copy: the source may be an mmap
        if hint == "compressed":
            return self._submit(lambda: (data, "store", "", len(data)), len(data))

        def job():
            ch = chain if chain is not None else \
                self._choose_chain(data, cands or _chains(dt, hint, cols), align)[0]
            c, st = self._encode(_filter(data, ch))
            return st, c, ch, len(data)
        return self._submit(job, len(data))

    def lossy_allowed(self, kind: str, name: str | None, n: int) -> bool:
        if self.o.lossless or self._exact_only or n < self.o.min_elems:
            return False
        if name and _PROTECT.search(name.lower()):
            return False
        if kind in ("weights", "array"):
            return True
        if kind in ("mesh", "audio", "unknown-float", "unknown-audio"):
            return self.o.aggressive
        return False

    def target(self, kind: str) -> float:
        return self.o.quality * TARGET_FACTOR.get(kind, 1.0)

    def numeric(self, parts: list, data, dt: str, kind: str, cols: int = 1, name=None):
        k = _isz(dt)
        n = len(data) // k
        body, tail = data[:n * k], data[n * k:]
        if cols > 1 and n % cols:
            cols = 1
        is_floatish = dt == "bf16" or np.dtype(dt).kind == "f" or (dt == "<i2" and kind.endswith("audio"))
        chain = None
        if n and is_floatish and self.lossy_allowed(kind, name, n):
            arr = _to_float(bytes(body), dt)
            bits = _bits_for(round(self.target(kind) * 0.98, 6))
            if bits is not None and np.isfinite(arr).all() and np.abs(arr).max() > 0:
                chain, ratio = self._choose_chain(body, _chains(dt, "num", cols))
                est_lossless = (ratio or 1.0) * len(body)
                zf = float((arr == 0).mean())
                zbits = 0.0 if zf in (0.0, 1.0) else -(zf * math.log2(zf) + (1 - zf) * math.log2(1 - zf))
                est_lossy = n * (bits + 16 / TQ_BLOCK + zbits) / 8 + 700 * (n // TQ_CHUNK + 1)
                if est_lossy < 0.85 * est_lossless:
                    if cols > 1:
                        arr = arr.reshape(-1, cols).T.ravel()
                    parts.append(self._tq(arr, dt, bits, cols, kind, name))
                    self.lit(parts, tail)
                    return
        if chain is None and len(body) <= 4096:
            self.lit(parts, body)
        else:
            parts.append({"k": "blob", "b": self.lossless_blob(body, "num", dt, cols, chain)})
        self.lit(parts, tail)

    def _tq(self, arr, dt, bits, cols, kind, name):
        zmask = arr == 0                      # exact zeros are restored exactly
        has_z = bool(zmask.any())
        target = self.target(kind)
        part = {"k": "tq", "b": None, "dt": dt, "n": int(arr.size), "cols": cols,
                "bits": round(bits, 4), "err": None, "kind": kind, "center": None}

        def job():
            center, nd = _block_stats(arr, target)
            part["center"] = center
            uq = UniversalTurboQuant(bits=bits, axis=None, block_size=TQ_BLOCK, norm_dtype=nd,
                                     center=center)
            chunks, err_num, err_den = [], 0.0, 0.0
            for i in range(0, arr.size, TQ_CHUNK):
                x = arr[i:i + TQ_CHUNK]
                qt = uq.encode(x)
                chunks.append(qt.to_bytes())
                if i == 0:
                    xh = uq.decode(qt).astype(np.float64)
                    if has_z:
                        xh[zmask[:x.size]] = 0.0
                    err_num, err_den = float(((x - xh) ** 2).sum()), float((x.astype(np.float64) ** 2).sum())
            part["err"] = math.sqrt(err_num / max(err_den, 1e-300))
            raw = struct.pack("<I", len(chunks)) + b"".join(struct.pack("<I", len(c)) + c for c in chunks)
            c, st = self._encode(raw)
            return st, c, "", len(raw)
        part["b"] = self._submit(job, arr.nbytes)
        if has_z:
            zb = np.packbits(zmask).tobytes()
            part["z"] = self.lossless_blob(zb, "binary", chain="")
        return part

    # ── file-level dispatch ───────────────────────────────────────────────
    def plan(self, data, name: str, depth: int = 0) -> dict:
        fmt = _detect(data, name) if depth < 3 else "generic"
        why = None                              # why a Blender/zstd file couldn't use its handler
        if fmt != "generic":
            cp = self.checkpoint()
            try:
                p = getattr(self, "_h_" + fmt)(data, name, depth)
                p["fmt"] = fmt
                return p
            except _JobError:
                raise
            except Exception as e:  # malformed / unsupported → generic, byte-exact
                self.rollback(cp)
                if self.o.verbose and not isinstance(e, _Fallback):
                    print(f"  note: {name}: {fmt} parser fell back ({e})", file=sys.stderr)
                if fmt in ("blend", "zstd"):
                    why = str(e)
        p = self._h_generic(data, name, depth)
        p["fmt"] = "generic"
        if why:
            p["note"] = why
        return p

    # safetensors ──────────────────────────────────────────────────────────
    def _h_safetensors(self, d, name, depth):
        hl = struct.unpack("<Q", bytes(d[:8]))[0]
        header = json.loads(bytes(d[8:8 + hl]))
        base = 8 + hl
        dmap = {"F32": "<f4", "F16": "<f2", "BF16": "bf16", "F64": "<f8", "I64": "<i8",
                "I32": "<i4", "I16": "<i2", "I8": "|i1", "U8": "|u1", "BOOL": "|b1",
                "U16": "<u2", "U32": "<u4", "U64": "<u8", "F8_E4M3": "|u1", "F8_E5M2": "|u1"}
        ts = sorted((v["data_offsets"][0], v["data_offsets"][1], k, v["dtype"])
                    for k, v in header.items() if k != "__metadata__")
        parts, pos = [], base
        self.lit(parts, d[:base], "text")
        for b, e, tname, dt in ts:
            b, e = b + base, e + base
            if b < pos or e > len(d):
                raise _Fallback("overlapping tensors")
            self.lit(parts, d[pos:b])
            npdt = dmap.get(dt, "|u1")
            self.numeric(parts, d[b:e], npdt, "weights", name=tname)
            pos = e
        self.lit(parts, d[pos:])
        return {"h": "cat", "parts": parts}

    # GGUF ─────────────────────────────────────────────────────────────────
    def _h_gguf(self, d, name, depth):
        start, ts = _gguf_layout(d)
        parts = []
        self.lit(parts, d[:start], "text")
        pos = start
        for i, (off, tname, dims, typ) in enumerate(ts):
            b = start + off
            e = start + ts[i + 1][0] if i + 1 < len(ts) else len(d)
            if b < pos or e > len(d):
                raise _Fallback("gguf layout")
            self.lit(parts, d[pos:b])
            if typ in _GGUF_FLOAT:
                dt = _GGUF_FLOAT[typ]
                nbytes = int(np.prod(dims)) * _isz(dt)
                self.numeric(parts, d[b:b + nbytes], dt, "weights", name=tname)
                self.lit(parts, d[b + nbytes:e])
            else:   # already-quantized block formats: keep exact
                if e - b > LIT_MAX:
                    parts.append({"k": "blob", "b": self.lossless_blob(d[b:e], "binary")})
                else:
                    self.lit(parts, d[b:e])
            pos = e
        self.lit(parts, d[pos:])
        return {"h": "cat", "parts": parts}

    # NumPy .npy ───────────────────────────────────────────────────────────
    def _h_npy(self, d, name, depth):
        ver = d[6]
        if ver == 1:
            hl, st = struct.unpack("<H", bytes(d[8:10]))[0], 10
        else:
            hl, st = struct.unpack("<I", bytes(d[8:12]))[0], 12
        hdr = ast.literal_eval(bytes(d[st:st + hl]).decode("latin1"))
        dt = np.dtype(hdr["descr"])
        if dt.hasobject or dt.fields:
            raise _Fallback("structured npy")
        ds = st + hl
        nbytes = int(np.prod(hdr["shape"])) * dt.itemsize
        parts = []
        self.lit(parts, d[:ds], "text")
        if dt.kind == "c":
            half = np.dtype(dt.byteorder.replace("|", "<") + f"f{dt.itemsize // 2}")
            self.numeric(parts, d[ds:ds + nbytes], half.str, "array", cols=2)
        else:
            self.numeric(parts, d[ds:ds + nbytes], dt.str, "array")
        self.lit(parts, d[ds + nbytes:])
        return {"h": "cat", "parts": parts}

    # ZIP (PyTorch checkpoints, .npz, game packs) ──────────────────────────
    def _zip_may_be_lossy(self, zf, infos, torch_dt, depth) -> bool:
        """Cheap, conservative pre-check: False only if no member could end up
        TurboQuant-ed, in which case the zip would be kept byte-exact anyway and
        planning every member (then throwing it away) is wasted work."""
        if self.o.lossless:
            return False
        min_bytes = 2 * self.o.min_elems          # smallest float type is 2 bytes
        for zi in infos:
            if zi.file_size < min_bytes or zi.is_dir():
                continue
            if zi.filename in torch_dt:
                dt = torch_dt[zi.filename]
                if dt == "bf16" or np.dtype(dt).kind == "f":
                    return True
                continue
            if self.o.aggressive:
                return True
            if depth + 1 < 3:
                with zf.open(zi) as fh:
                    head = fh.read(16)
                if _detect(head, zi.filename) in ("gguf", "npy", "zip") or head[8:9] == b"{":
                    return True                    # (a "{" at byte 8 may start a safetensors header)
        return False

    def _h_zip(self, d, name, depth):
        # read members straight from the mmap (no full copy) where zipfile supports it
        src = d if isinstance(d, mmap.mmap) and hasattr(d, "seekable") else io.BytesIO(bytes(d))
        zf = zipfile.ZipFile(src)
        infos = zf.infolist()
        if any(zi.flag_bits & 0x1 for zi in infos):
            raise _Fallback("encrypted zip")
        torch_dt = {}
        for zi in infos:
            if zi.filename.endswith("data.pkl"):
                prefix = zi.filename[:-len("data.pkl")]
                for key, dt in _torch_storage_dtypes(zf.read(zi)).items():
                    torch_dt[prefix + "data/" + key] = dt
        if not self._zip_may_be_lossy(zf, infos, torch_dt, depth):
            raise _Fallback("zip without lossy members")
        aligned = True
        members, lossy = [], False
        for zi in infos:
            if zi.compress_type == zipfile.ZIP_STORED and zi.file_size:
                lo = zi.header_offset
                fn, ex = struct.unpack("<HH", bytes(d[lo + 26:lo + 30]))
                aligned &= (lo + 30 + fn + ex) % 64 == 0
            content = zf.read(zi)
            if zi.filename in torch_dt:
                parts = []
                dt = torch_dt[zi.filename]
                self.numeric(parts, content, dt, "weights", name=zi.filename)
                plan = {"h": "cat", "parts": parts, "fmt": "torch-storage"}
            elif zi.is_dir() or not content:
                plan = {"h": "cat", "parts": [], "fmt": "empty"}
            else:
                plan = self.plan(content, zi.filename, depth + 1)
            lossy |= _plan_lossy(plan)
            members.append({"name": zi.filename, "dt": list(zi.date_time), "ct": zi.compress_type,
                            "ea": zi.external_attr, "ia": zi.internal_attr, "cs": zi.create_system,
                            "cm": base64.b64encode(zi.comment).decode(),
                            "ex": base64.b64encode(_strip_extra(zi.extra)).decode(),
                            "crc": zi.CRC, "plan": plan})
        if not lossy:      # nothing to gain from rebuilding: keep the zip byte-exact
            raise _Fallback("zip without lossy members")
        return {"h": "zip", "members": members, "align": 64 if aligned else 0,
                "comment": base64.b64encode(zf.comment).decode(),
                "torch": bool(torch_dt)}

    # glTF binary (.glb) ───────────────────────────────────────────────────
    def _h_glb(self, d, name, depth):
        magic, ver, length = struct.unpack("<4sII", bytes(d[:12]))
        if ver != 2:
            raise _Fallback("glb version")
        o, chunks = 12, []
        while o + 8 <= min(length, len(d)):
            cl, ct = struct.unpack("<I4s", bytes(d[o:o + 8]))
            chunks.append((ct, o + 8, cl))
            o += 8 + cl
        if not chunks or chunks[0][0] != b"JSON":
            raise _Fallback("glb json")
        gl = json.loads(bytes(d[chunks[0][1]:chunks[0][1] + chunks[0][2]]))
        binc = next((c for c in chunks if c[0] == b"BIN\x00"), None)
        parts = []
        if binc is None:
            self.lit(parts, d, "text")
            return {"h": "cat", "parts": parts}
        bs, bl = binc[1], binc[2]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
        ctype = {5120: "|i1", 5121: "|u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
        views = gl.get("bufferViews", [])
        use = {i: [] for i in range(len(views))}
        for a in gl.get("accessors", []):
            if "bufferView" in a:
                use[a["bufferView"]].append(a)
        images = {im["bufferView"] for im in gl.get("images", []) if "bufferView" in im}
        regs = []
        for i, v in enumerate(views):
            if v.get("buffer", 0) != 0:
                continue
            regs.append((bs + v.get("byteOffset", 0), v["byteLength"], i, v))
        regs.sort()
        self.lit(parts, d[:bs], "text")
        pos = bs
        for start, blen, i, v in regs:
            if start < pos or start + blen > bs + bl:
                raise _Fallback("overlapping bufferViews")
            self.lit(parts, d[pos:start])
            seg = d[start:start + blen]
            acc = use[i]
            if i in images:
                if blen > LIT_MAX:
                    parts.append({"k": "blob", "b": self.lossless_blob(seg, "compressed")})
                else:
                    self.lit(parts, seg)
            elif acc and all(a.get("componentType") == 5126 for a in acc) and blen % 4 == 0 \
                    and (start - bs) % 4 == 0:
                if v.get("byteStride"):
                    cols = v["byteStride"] // 4
                elif len(acc) == 1:
                    cols = ncomp.get(acc[0].get("type"), 1)
                else:
                    cols = 1
                self.numeric(parts, seg, "<f4", "mesh", cols=cols)
            elif acc and len({a.get("componentType") for a in acc}) == 1 and not v.get("byteStride"):
                self.numeric(parts, seg, ctype.get(acc[0]["componentType"], "|u1"), "index")
            else:
                self.lit(parts, seg)
            pos = start + blen
        self.lit(parts, d[pos:])
        return {"h": "cat", "parts": parts}

    # WAV ──────────────────────────────────────────────────────────────────
    def _h_wav(self, d, name, depth):
        o, fmt, parts, pos = 12, None, [], 0
        while o + 8 <= len(d):
            cid, cl = struct.unpack("<4sI", bytes(d[o:o + 8]))
            body = o + 8
            if cid == b"fmt ":
                af, ch, _, _, _, bits = struct.unpack("<HHIIHH", bytes(d[body:body + 16]))
                if af == 0xFFFE and cl >= 26:
                    af = struct.unpack("<H", bytes(d[body + 24:body + 26]))[0]
                fmt = (af, ch, bits)
            elif cid == b"data" and fmt:
                end = min(body + cl, len(d))
                self.lit(parts, d[pos:body])
                af, ch, bits = fmt
                if af == 1 and bits == 16:
                    self.numeric(parts, d[body:end], "<i2", "audio", cols=ch)
                elif af == 3 and bits == 32:
                    self.numeric(parts, d[body:end], "<f4", "audio", cols=ch)
                else:
                    self.lit(parts, d[body:end])
                pos = end
            o = body + cl + (cl & 1)
        self.lit(parts, d[pos:])
        return {"h": "cat", "parts": parts}

    # Anything else: light-AI segmentation ─────────────────────────────────
    def _h_generic(self, d, name, depth):
        parts = []
        if len(d) < GENERIC_MIN:
            self.lit(parts, d)
            return {"h": "cat", "parts": parts}
        segs = segment(d, self.ai)
        numeric = sum(b - a for a, b, lab, _ in segs if lab in ("f32", "f16", "bf16", "pcm16"))
        packed = sum(b - a for a, b, lab, p in segs if lab == "compressed" and p >= 0.8)
        may_lossy = self.o.aggressive and not self.o.lossless and numeric
        if not may_lossy and numeric < 0.2 * len(d) and packed < 0.2 * len(d):
            # mostly code/text/binary: one stream keeps the most context
            self.lit(parts, d, "binary")
            return {"h": "cat", "parts": parts}
        for a, b, lab, p in segs:
            seg = d[a:b]
            if lab == "compressed" and p >= 0.8:
                if b - a > LIT_MAX:
                    parts.append({"k": "blob", "b": self.lossless_blob(seg, "compressed")})
                else:
                    self.lit(parts, seg)
            elif lab in ("text", "binary", "compressed"):
                self.lit(parts, seg, lab if lab == "text" else "binary")
            else:
                dt = {"f32": "<f4", "f16": "<f2", "bf16": "bf16", "pcm16": "<i2"}[lab]
                b8 = np.frombuffer(seg, np.uint8, min(len(seg), 65536))
                if lab == "f32":
                    ph = _f32_stats(b8)[1]
                elif lab == "pcm16":
                    ph = _pcm_stats(b8)[1]
                else:
                    ph = _h16_stats(b8, lab == "bf16")[1]
                kind = "unknown-audio" if lab == "pcm16" else "unknown-float"
                if p < 0.9:          # per-value checks below do the fine-grained gating
                    kind = "unknown-lowconf"
                self.lit(parts, seg[:ph])
                body = seg[ph:]
                if kind != "unknown-lowconf" and self.lossy_allowed(kind, None, len(body) // _isz(dt)):
                    # window labels are coarse: only let TurboQuant touch the exact
                    # sub-ranges where every value looks like real data of this type
                    for a2, b2, ok in _eligible_runs(body, lab):
                        self.numeric(parts, body[a2:b2], dt, kind if ok else "unknown-lowconf")
                else:
                    self.numeric(parts, body, dt, "unknown-lowconf")
        return {"h": "cat", "parts": parts}

    # Blender .blend ───────────────────────────────────────────────────────
    def _h_blend(self, d, name, depth):
        """Structure-aware and always lossless (a .blend is a working file).
        Block headers go in one stream, small blocks are grouped by data type
        so same-sized records line up for the filters, and large arrays get
        their own blob with a filter picked by trial. Blocks are cut into
        segments so a restore never holds more than about BLEND_SEG at once."""
        hl, fmt, blocks, end = _blend_scan(d)
        hs = _BLEND_BH[fmt][0].size
        # Large blocks that repeat an earlier block of the same size (shape keys
        # are near-copies of the mesh, for instance) are stored as an XOR with
        # it, which is mostly zeros. The restore keeps the latest block of each
        # such size, within BLEND_REF_KEEP bytes.
        self._refs = {"last": {}, "sizes": set(), "kept": 0}
        segs, i = [], 0
        while i < len(blocks):
            j, small = i, 0
            while j < len(blocks) and small < BLEND_SEG and j - i < BLEND_SEG_BLOCKS:
                if blocks[j][3] < BLEND_BIG:
                    small += blocks[j][3]
                j += 1
            segs.append(self._blend_segment(d, hs, blocks[i:j]))
            i = j
        del self._refs
        plan = {"h": "blend", "v": 1, "bh": fmt, "head": base64.b64encode(bytes(d[:hl])).decode(),
                "segs": segs, "blocks": len(blocks), "tail": []}
        self.lit(plan["tail"], d[end:])
        return plan

    def _blend_segment(self, d, hs, blocks) -> dict:
        heads, big, groups, order = bytearray(), [], {}, []
        for o, code, sdna, ln, nr in blocks:
            heads += d[o:o + hs]
            if ln >= BLEND_BIG:
                big.append(self._blend_big(d, o + hs, ln, nr))
            else:
                key = (code, sdna)
                if key not in groups:
                    groups[key] = [0, set()]
                    order.append(key)
                groups[key][0] += ln
                groups[key][1].add(ln // nr if nr > 0 and ln % nr == 0 else -1)
        # each type with enough bytes gets its own stream; tiny ones share one
        gid, members = {}, []
        for key in order:
            total, recs = groups[key]
            if total >= BLEND_TINY_GROUP:
                gid[key] = len(members)
                members.append([bytearray(), recs.pop() if len(recs) == 1 else -1])
        shared = len(members)
        route = np.empty(len(blocks), "<u4")
        for k, (o, code, sdna, ln, nr) in enumerate(blocks):
            if ln >= BLEND_BIG:
                route[k] = _BLEND_ROUTE_BIG
                continue
            g = gid.get((code, sdna), shared)
            if g == shared and len(members) == shared:
                members.append([bytearray(), -1])
            members[g][0] += d[o + hs:o + hs + ln]
            route[k] = g
        gblobs = []
        for data, rec in members:
            if rec > 1:
                cands = [f"s{rec}", ""] + ([f"c{rec // 4}.4,s4"] if rec % 4 == 0 and rec > 4 else [])
                gblobs.append(self.lossless_blob(data, cands=cands, align=rec))
            else:
                gblobs.append(self.lossless_blob(data, cands=["", "s4", "d1"], align=4))
        return {"n": len(blocks),
                "heads": self.lossless_blob(heads, cands=[f"s{hs}", ""], align=hs),
                "route": self.lossless_blob(route.tobytes(), chain=""),
                "groups": gblobs, "big": big}

    def _blend_big(self, d, at: int, ln: int, nr: int):
        """One large block: a blob id, or {"b": id, "x": 1} when stored as an
        XOR with the previous kept block of the same size ("k": 1 marks a block
        the restore must keep for a later one)."""
        payload = d[at:at + ln]
        if bytes(payload[:4]).startswith(_COMPRESSED_MAGIC):   # packed PNG/JPEG/audio...
            return self.lossless_blob(payload, "compressed")
        entry, refs = {}, self._refs
        prev = refs["last"].get(ln)
        if prev is not None:
            ref_entry, ref_at = prev
            # a restore keeps one block per size, so the budget counts sizes
            if _same_words(d, at, ref_at, ln) >= BLEND_REF_MIN_SAME and \
                    (ln in refs["sizes"] or refs["kept"] + ln <= BLEND_REF_KEEP):
                if ln not in refs["sizes"]:
                    refs["sizes"].add(ln)
                    refs["kept"] += ln
                ref_entry["k"] = 1
                entry["x"] = 1
                payload = (np.frombuffer(payload, np.uint8) ^ np.frombuffer(d[ref_at:ref_at + ln], np.uint8)).tobytes()
        rec = ln // nr if nr > 1 and ln % nr == 0 else 0
        if rec > 1:                            # a typed struct array
            cands = [f"s{rec}", ""] + ([f"c{rec // 4}.4,s4", "d4,s4"] if rec % 4 == 0 and rec > 4 else [])
            entry["b"] = self.lossless_blob(payload, cands=cands, align=rec)
        else:
            # raw arrays (Blender 4+ attributes: float3 positions, float2 UVs,
            # int corner/edge indices, colours ...): let a trial pick the stride
            entry["b"] = self.lossless_blob(payload, cands=["", "s4", "s8", "s12", "s2", "d4,s4", "d1"], align=24)
        refs["last"][ln] = (entry, at)         # the newest block of this size is the next reference
        return entry

    # zstd files, including .blend files Blender saved compressed ─────────
    def _h_zstd(self, d, name, depth):
        """Unwrap a zstd file to pack what is inside, if this computer can
        rebuild the original compressed bytes exactly. Each frame is
        recompressed and compared now; frames that rebuild are stored as their
        contents plus an 8-byte fingerprint, the rest are kept as they are."""
        if _zstd is None or depth >= 2:
            raise _Fallback("zstandard not installed" if _zstd is None else "nested too deep")
        frames = _zstd_frames(d)
        zf = [f for f in frames if f[0] == "z"]
        if not zf:
            raise _Fallback("no zstd frames")
        ck, cs = _zstd_settings(bytes(d[zf[0][1]:zf[0][1] + 5]))
        if any(_zstd_settings(bytes(d[o:o + 5])) != (ck, cs) for _, o, _ in zf):
            raise _Fallback("mixed zstd frame settings")
        workdir = os.path.dirname(os.path.abspath(getattr(self.fh, "name", "") or ".")) or None
        inner_cap = max(32 * len(d), 256 << 20)
        with tempfile.TemporaryFile(dir=workdir) as tmp:
            sizes, total, dec = [], 0, _zstd.ZstdDecompressor()
            for kind, o, ln in frames:
                if kind == "s":
                    sizes.append(0)
                    continue
                raw = dec.decompressobj().decompress(bytes(d[o:o + ln]))
                total += len(raw)
                if total > inner_cap:
                    raise _Fallback("expands too much to unwrap")
                tmp.write(raw)
                sizes.append(len(raw))
            tmp.flush()
            if total == 0:
                raise _Fallback("empty zstd file")
            inner = mmap.mmap(tmp.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                return self._zstd_plan(d, name, depth, frames, sizes, inner, ck, cs)
            finally:
                inner.close()

    def _zstd_plan(self, d, name, depth, frames, sizes, inner, ck, cs) -> dict:
        offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        zidx = [i for i, f in enumerate(frames) if f[0] == "z"]
        # the original level: try the usual one first, on a mid-sized frame (on a
        # tiny frame several levels can give the same bytes)
        probe = min(zidx, key=lambda i: (sizes[i] < 4096, abs(sizes[i] - 65536)))
        want = bytes(d[frames[probe][1]:frames[probe][1] + frames[probe][2]])
        piece = inner[offs[probe]:offs[probe + 1]]
        level = next((lv for lv in (3, 1, 2, *range(4, 20), -1, -2, -3, -4, -5)
                      if _zstd_redo(lv, ck, cs, piece) == want), None)
        if level is None:
            raise _Fallback("can't rebuild this zstd compression exactly here")

        def same(i):
            kind, o, ln = frames[i]
            got = _zstd_redo(level, ck, cs, inner[offs[i]:offs[i + 1]])
            return got == bytes(d[o:o + ln]), _fhash(got)
        pool = self.trials or ThreadPoolExecutor(1)
        try:
            checks = dict(zip(zidx, pool.map(same, zidx)))
        finally:
            if pool is not self.trials:
                pool.shutdown()
        rebuilt = sum(frames[i][2] for i in zidx if checks[i][0])
        if rebuilt < ZSTD_MIN_REBUILT * len(d):
            raise _Fallback(f"only {rebuilt / len(d):.0%} of the compressed bytes rebuild exactly here")
        table, stored = bytearray(), []
        for i, (kind, o, ln) in enumerate(frames):
            if kind == "z" and checks[i][0]:
                table += _FRAME.pack(0, sizes[i], checks[i][1])
            else:                              # seek tables, frames that don't rebuild
                table += _FRAME.pack(1, sizes[i], b"\0" * 8)
                piece = []                     # one list per piece: lit() would merge neighbours
                self.lit(piece, d[o:o + ln])
                stored.append(piece)
        cp = self.checkpoint()
        self._exact_only += 1                  # rebuilt frames must match: no approximation inside
        try:
            inner_plan = self.plan(inner, name, depth + 1)
            if inner_plan.get("h") not in ("cat", "blend") or _plan_lossy(inner_plan):
                self.rollback(cp)
                inner_plan = self._h_generic(inner, name, depth + 1)
                inner_plan["fmt"] = "generic"
        finally:
            self._exact_only -= 1
        return {"h": "wrap", "c": "zstd", "v": 1, "level": level, "ck": ck, "cs": cs,
                "lib": ".".join(map(str, _zstd.ZSTD_VERSION)), "pyzstd": _zstd.__version__,
                "frames": self.lossless_blob(table, chain=""), "nf": len(frames), "stored": stored,
                "inner": inner_plan, "isize": int(offs[-1]), "isha": _sha(inner)}


def _eligible_runs(seg, lab: str, min_bytes: int = 16384):
    """Split a phase-aligned segment into (start, end, eligible) byte ranges.
    A 64-value sub-block is eligible only if every value is plausible for the
    type, so headers, padding and foreign data at boundaries stay lossless."""
    if lab == "f32":
        k, sub = 4, 64
        ok, _ = _f32_ok(np.frombuffer(seg, "<u4", len(seg) // 4))
    elif lab in ("f16", "bf16"):
        k, sub = 2, 64
        u = np.frombuffer(seg, "<u2", len(seg) // 2)
        if lab == "bf16":
            ok, _ = _h16_ok(u, True)
        else:                       # any finite, non-subnormal half (wider than the AI feature)
            e = (u >> 10) & 0x1F
            ok = ((e >= 1) & (e <= 29)) | ((u & 0x7FFF) == 0)
    else:  # pcm16: judge smoothness per 128-sample sub-block
        k, sub = 2, 128
        x = np.frombuffer(seg, "<i2", len(seg) // 2).astype(np.int32)
        ns = x.size // sub
        blk = x[:ns * sub].reshape(ns, sub)
        d1 = np.abs(np.diff(blk, axis=1)).mean(1)
        d2 = np.abs(blk[:, 2:] - blk[:, :-2]).mean(1)
        good = np.minimum(d1, d2) / (np.abs(blk).mean(1) + 1.0) < 0.8
        ok = None
    if ok is not None:
        ns = ok.size // sub
        good = ok[:ns * sub].reshape(ns, sub).all(1)
    step = k * sub
    runs, i = [], 0
    while i < good.size:
        j = i
        while j < good.size and good[j] == good[i]:
            j += 1
        flag = bool(good[i]) and (j - i) * step >= min_bytes
        if runs and runs[-1][2] == flag:
            runs[-1][1] = j * step
        else:
            runs.append([i * step, j * step, flag])
        i = j
    end = runs[-1][1] if runs else 0
    if end < len(seg):
        if runs and not runs[-1][2]:
            runs[-1][1] = len(seg)
        else:
            runs.append([end, len(seg), False])
    return [tuple(r) for r in runs]


def _block_stats(arr: np.ndarray, target: float, rows_per_chunk: int = TQ_CHUNK // TQ_BLOCK):
    """Decide mean-centring and norm precision for a tensor.
    Small tensors use one pass; big ones are streamed in 4M-element chunks
    instead of materialising several full float64 copies (which could exhaust
    memory on multi-GB tensors). Per-block values are identical either way."""
    nb = -(-arr.size // TQ_BLOCK)

    def rows(r0, r1):
        lo, hi = r0 * TQ_BLOCK, min(r1 * TQ_BLOCK, arr.size)
        out = np.zeros((r1 - r0) * TQ_BLOCK, np.float64)
        out[:hi - lo] = arr[lo:hi]
        return out.reshape(r1 - r0, TQ_BLOCK)

    if nb <= rows_per_chunk:
        blocks = rows(0, nb)
        means = blocks.mean(1)
        center = float((means ** 2).sum()) * TQ_BLOCK > 0.05 * float((blocks ** 2).sum())
        if center:
            blocks = blocks - means[:, None]
        norms = np.sqrt((blocks ** 2).sum(1))
        nz = norms[norms > 0]
        nmax, nzmin = norms.max(), (nz.min() if nz.size else None)
    else:
        means, sumsq = np.empty(nb), 0.0
        spans = [(r, min(r + rows_per_chunk, nb)) for r in range(0, nb, rows_per_chunk)]
        for r0, r1 in spans:
            blk = rows(r0, r1)
            means[r0:r1] = blk.mean(1)
            sumsq += float((blk ** 2).sum())
        center = float((means ** 2).sum()) * TQ_BLOCK > 0.05 * sumsq
        nmax, nzmin = 0.0, None
        for r0, r1 in spans:
            blk = rows(r0, r1)
            if center:
                blk = blk - means[r0:r1, None]
            norms = np.sqrt((blk ** 2).sum(1))
            nmax = max(nmax, float(norms.max()))
            nz = norms[norms > 0]
            if nz.size:
                nzmin = float(nz.min()) if nzmin is None else min(nzmin, float(nz.min()))
    nd = "float16" if (nmax < 6e4 and (nzmin is None or nzmin > 1e-3) and target >= 0.005) else "float32"
    return bool(center), nd


def _strip_extra(extra: bytes) -> bytes:
    out, o = b"", 0
    while o + 4 <= len(extra):
        hid, sz = struct.unpack("<HH", extra[o:o + 4])
        if hid not in (0x0001, 0x4246):           # zip64 / torch padding
            out += extra[o:o + 4 + sz]
        o += 4 + sz
    return out


EXACT_PLANS = ("cat", "blend", "wrap")   # plans whose restore reproduces the input byte for byte


def _plan_lossy(plan: dict) -> bool:
    if plan.get("h") == "zip":
        return any(_plan_lossy(m["plan"]) for m in plan["members"])
    if plan.get("h") == "wrap":
        return _plan_lossy(plan["inner"])
    return any(p["k"] == "tq" for p in plan.get("parts", []))


def _plan_summary(plan: dict) -> dict:
    s = {"tq": 0, "bits": [], "err": []}

    def walk(p):
        if p.get("h") == "zip":
            for m in p["members"]:
                walk(m["plan"])
            return
        if p.get("h") == "wrap":
            return walk(p["inner"])
        for q in p.get("parts", []):
            if q["k"] == "tq":
                s["tq"] += 1
                s["bits"].append((q["bits"], q["n"]))
                s["err"].append((q["err"], q["n"]))
    walk(plan)
    return s


# ════════════════════════════════════════════════════════════════════════════
#  Public API: pack / unpack / info
# ════════════════════════════════════════════════════════════════════════════

def _read_input(path):
    size = os.path.getsize(path)
    if size == 0:
        return b"", None, None
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    return mm, mm, fh


def _sha(data) -> str:
    h = hashlib.sha256()
    mv = memoryview(data)
    step = 64 << 20
    for i in range(0, len(mv), step):
        h.update(mv[i:i + step])
    return h.hexdigest()


def pack(src: str, out: str | None = None, opts: Options | None = None) -> dict:
    """Pack a file or folder into a .tqz archive. Returns the manifest."""
    opts = opts or Options()
    src = os.path.abspath(src)
    out = os.path.abspath(out or (src.rstrip(os.sep) + ".tqz"))
    if out == src:
        raise ValueError("output archive would overwrite the input")
    is_dir = os.path.isdir(src)
    files, dirs = [], []
    if is_dir:
        for root, ds, fs in os.walk(src):
            ds.sort()
            for dname in ds:
                dirs.append(os.path.relpath(os.path.join(root, dname), src).replace(os.sep, "/"))
            for f in sorted(fs):
                full = os.path.join(root, f)
                if os.path.isfile(full) and not os.path.islink(full) and \
                        os.path.abspath(full) != out:
                    files.append((os.path.relpath(full, src), full))
    else:
        files.append((os.path.basename(src), src))

    t0 = time.time()
    try:
        with open(out, "w+b") as fh:
            pk = Packer(fh, opts)
            try:
                manifest, report, entries = _pack_files(pk, fh, files, dirs, src, is_dir, opts)
            finally:
                for pool in (pk.pool, pk.trials):
                    if pool is not None:
                        pool.shutdown(cancel_futures=True)
            total_out = fh.tell()
    except BaseException:
        try:                                    # never leave a half-written archive behind
            os.remove(out)
        except OSError:
            pass
        raise
    total_in = sum(e["size"] for e in entries)
    streams = set(pk.streams)
    lit_raw = sum(pk.blobs[i]["r"] for i in streams)
    lit_ratio = sum(pk.blobs[i]["n"] for i in streams) / lit_raw if lit_raw else 0.0
    rows = []
    for rel, size, blob_range, plan, litn in report:
        if litn is None:
            rows.append((rel, size, 0, plan))
            continue
        stored = sum(pk.blobs[i]["n"] for i in range(*blob_range) if i not in streams)
        rows.append((rel, size, stored + litn * lit_ratio, _describe(plan)))
    manifest["_report"] = {"rows": rows, "in": total_in, "out": total_out,
                           "seconds": time.time() - t0, "archive": out}
    if opts.verbose:
        _print_report(manifest["_report"])
    return manifest


def _pack_files(pk: "Packer", fh, files, dirs, src, is_dir, opts):
    entries, seen, report = [], {}, []
    for i, (rel, full) in enumerate(files):
        if opts.progress is not None:
            opts.progress(i, len(files), rel)
        data, mm, f = _read_input(full)
        try:
            st = os.stat(full)
            sha = _sha(data)
            ent = {"path": rel.replace(os.sep, "/"), "size": len(data), "sha256": sha,
                   "mode": st.st_mode & 0o7777, "mtime": st.st_mtime}
            if sha in seen:
                ent["same"] = seen[sha]
                entries.append(ent)
                report.append((rel, len(data), None, "duplicate (stored once)", None))
                continue
            seen[sha] = len(entries)
            b0, s0, t1 = len(pk.blobs), len(pk.solid), time.time()
            plan = pk.plan(data, rel)
            ent["plan"] = plan
            ent["exact"] = not _plan_lossy(plan) and plan.get("h") in EXACT_PLANS
            entries.append(ent)
            report.append((rel, len(data), (b0, len(pk.blobs)), plan, len(pk.solid) - s0))
            if opts.verbose:
                print(f"  {rel}  [{plan.get('fmt')}]  {time.time() - t1:.1f}s", file=sys.stderr)
        finally:
            if mm is not None:
                mm.close()
                f.close()
        if len(pk.solid) > SOLID_MAX:
            pk.flush_solid()
    pk.flush_solid()
    pk.close()                                  # every blob written, in id order
    manifest = {"tool": f"optima {__version__}", "kind": "dir" if is_dir else "file",
                "root": _root_name(src), "dirs": dirs,
                "entries": entries, "blobs": pk.blobs, "streams": pk.streams,
                "options": {"quality": opts.quality, "lossless": opts.lossless,
                            "aggressive": opts.aggressive, "level": opts.level}}
    mj = zlib.compress(json.dumps(manifest, separators=(",", ":")).encode(), 9)
    moff = fh.tell()
    fh.write(mj)
    fh.write(_FOOTER.pack(moff, len(mj), MAGIC))
    return manifest, report, entries


def _describe(plan) -> str:
    if plan.get("h") == "wrap":
        kept = sum(1 for _ in plan.get("stored", []))
        inner = _describe(plan["inner"])
        return (f"zstd, unwrapped and rebuilt exactly"
                f"{f' ({kept} piece(s) kept as is)' if kept else ''} -> {inner}")
    if plan.get("h") == "blend":
        return f"Blender file: {plan['blocks']:,} blocks, lossless"
    s = _plan_summary(plan)
    fmt = plan.get("fmt", "?")
    if s["tq"]:
        w = sum(n for _, n in s["bits"])
        bits = sum(b * n for b, n in s["bits"]) / w
        err = math.sqrt(sum(e * e * n for e, n in s["err"]) / w)
        return f"{fmt}: {s['tq']} part(s) TurboQuant ~{bits:.2f} bits, err {100 * err:.2f}%"
    return f"{fmt}: lossless"


def _human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or u == "TB":
            return f"{n:.1f} {u}" if u != "B" else f"{int(n)} B"
        n /= 1024


def _print_report(r):
    print(f"\n{'file':<44} {'original':>10} {'packed':>10} {'ratio':>7}  method")
    for rel, size, est, desc in r["rows"]:
        ratio = f"{size / est:.2f}x" if est else "—"
        print(f"{rel[:44]:<44} {_human(size):>10} {_human(est):>10} {ratio:>7}  {desc}")
    print(f"\ntotal {_human(r['in'])} -> {_human(r['out'])}  "
          f"({r['in'] / max(r['out'], 1):.2f}x)  in {r['seconds']:.1f}s  -> {r['archive']}")


class _HashingWriter:
    def __init__(self, fh):
        self.fh, self.h = fh, hashlib.sha256()

    def write(self, b):
        self.h.update(b)
        return self.fh.write(b)


def _root_name(path: str) -> str:
    """Name for a packed folder. A drive or share root ('E:\\', '/') has no
    name of its own, so it is called 'root'."""
    name = os.path.basename(os.path.abspath(path).rstrip("\\/"))
    return name if _safe_rel(name, single=True) else "root"


def _safe_rel(p, single: bool = False) -> bool:
    """True if `p` is a relative path that stays inside whatever folder it is
    joined to on this system: no absolute path, no '..', '.' or empty parts, no
    NUL. On Windows '\\' also separates and ':' is refused (drive letters,
    alternate data streams); on POSIX both are ordinary name characters."""
    nt = os.name == "nt"
    if not isinstance(p, str) or not p or "\x00" in p or p[0] in ("/\\" if nt else "/"):
        return False
    parts = re.split(r"[/\\]", p) if nt else p.split("/")
    if single and len(parts) != 1:
        return False
    return all(x not in ("", ".", "..") and not (nt and ":" in x) for x in parts)


def _check_manifest(m) -> None:
    """Refuse archives whose paths would write outside the destination."""
    def bad(why):
        raise ValueError(f"unsafe or damaged archive: {why}")
    if not isinstance(m, dict) or m.get("kind") not in ("file", "dir") or not isinstance(m.get("entries"), list):
        bad("unreadable index")
    ents = m["entries"]
    if m["kind"] == "file":
        if len(ents) != 1 or not isinstance(ents[0], dict) or not _safe_rel(ents[0].get("path"), single=True):
            bad("the file name is not a plain name")
    else:
        if not _safe_rel(m.get("root"), single=True):
            bad(f"folder name {m.get('root')!r} points outside the destination")
        for d in m.get("dirs", []):
            if not _safe_rel(d):
                bad(f"folder {d!r} points outside the destination")
    for i, e in enumerate(ents):
        if not isinstance(e, dict) or not _safe_rel(e.get("path")):
            bad(f"path {e.get('path') if isinstance(e, dict) else e!r} points outside the destination")
        if "same" in e:
            s = e["same"]
            if not isinstance(s, int) or not 0 <= s < len(ents) or s == i or "same" in ents[s]:
                bad(f"bad duplicate reference in {e['path']!r}")


def _inside(path: str, folder: str) -> bool:
    """True if `path` (after resolving links) is `folder` or inside it."""
    p, f = os.path.realpath(path), os.path.realpath(folder)
    return p == f or p.startswith(f.rstrip(os.sep) + os.sep)


# Error target per kind of data, as a fraction of --quality. Meshes and audio
# get tighter targets because their errors are easier to see or hear.
TARGET_FACTOR = {"mesh": 0.25, "audio": 0.5, "unknown-audio": 0.5}


class _FrameWriter:
    """Takes the unwrapped contents of a zstd file as they are restored and
    writes the original compressed file: each frame is recompressed with the
    original settings and must match its stored 8-byte fingerprint; frames that
    couldn't be rebuilt when packing (and seek tables) are copied as stored.
    Frames are compressed on worker threads and written in order."""

    def __init__(self, ar: "Archive", plan: dict, out):
        if _zstd is None:
            raise _RebuildError("this archive holds a zstd-compressed file; restoring it needs the "
                                "zstandard package (pip install zstandard)")
        self.ar, self.out, self.plan = ar, out, plan
        table = ar.blob(plan["frames"])
        if len(table) != plan["nf"] * _FRAME.size:
            raise ValueError("damaged archive: frame table")
        self.frames = list(_FRAME.iter_unpack(table))
        self.stored = iter(plan["stored"])
        self.i, self.buf, self.pos = 0, bytearray(), 0
        self.q: deque = deque()
        self.pool = ar.chunk_pool
        self.args = (int(plan["level"]), bool(plan["ck"]), bool(plan["cs"]))

    def write(self, b):
        self.buf += b
        self._advance()

    def _advance(self):
        while self.i < len(self.frames):
            kind, n, fp = self.frames[self.i]
            if self.pos + n > len(self.buf):
                break
            raw = bytes(self.buf[self.pos:self.pos + n])
            self.pos += n
            if kind == 0:
                job = (lambda r=raw: _zstd_redo(*self.args, r))
                self.q.append((self.pool.submit(job) if self.pool else _Done(job()), fp))
                self._drain(len(self.q) > 8)
            else:
                self._drain(True)
                for p in next(self.stored):
                    self.out.write(self.ar._part(p))
            self.i += 1
        if self.pos > (16 << 20) or self.pos == len(self.buf):
            del self.buf[:self.pos]
            self.pos = 0

    def _drain(self, all_: bool):
        while self.q and (all_ or self.q[0][0].done()):
            fut, fp = self.q.popleft()
            frame = fut.result()
            if _fhash(frame) != fp:
                p = self.plan
                raise _RebuildError(
                    f"this file was compressed with zstd {p['lib']}, which rebuilds it byte for byte, but this "
                    f"computer has zstd {'.'.join(map(str, _zstd.ZSTD_VERSION))}, which compresses slightly "
                    f"differently. Install the matching version (pip install zstandard=={p['pyzstd']}) and "
                    f"unpack again, or unpack with --plain to get the same contents uncompressed")

            self.out.write(frame)

    def close(self):
        self._advance()
        self._drain(True)
        if self.i != len(self.frames) or self.pos != len(self.buf):
            raise ValueError("damaged archive: contents don't match the frame table")


class _Done:
    def __init__(self, v):
        self.v = v

    def done(self):
        return True

    def result(self):
        return self.v


class Archive:
    """Reads a .tqz. Parts and TurboQuant chunks are decoded on worker threads
    (decompressors and numpy release the GIL) and written in order."""

    _LOOKAHEAD = 3

    def __init__(self, path: str, threads: int = 0):
        self.fh = open(path, "rb")
        self.fh.seek(-_FOOTER.size, os.SEEK_END)
        moff, mlen, mg = _FOOTER.unpack(self.fh.read(_FOOTER.size))
        if mg != MAGIC:
            raise ValueError("not an Optima archive (.tqz)")
        self.fh.seek(moff)
        try:
            self.m = json.loads(zlib.decompress(self.fh.read(mlen)))
            _check_manifest(self.m)
        except BaseException:
            self.fh.close()
            raise
        self._streams: dict = {}
        self._io = threading.Lock()
        self._slock = threading.Lock()
        n = max(1, int(threads) or min(os.cpu_count() or 1, 8))
        self.parts_pool = ThreadPoolExecutor(n) if n > 1 else None
        self.chunk_pool = ThreadPoolExecutor(n) if n > 1 else None

    def close(self):
        for pool in (self.parts_pool, self.chunk_pool):
            if pool is not None:
                pool.shutdown()
        self.fh.close()

    def _read(self, off: int, n: int) -> bytes:
        with self._io:
            self.fh.seek(off)
            return self.fh.read(n)

    def blob(self, i: int) -> bytes:
        b = self.m["blobs"][i]
        raw = _decompress(b["c"], self._read(b["o"], b["n"]), b["r"])
        return _filter(raw, b["f"], fwd=False)

    def stream(self, s: int) -> bytes:
        with self._slock:                    # keep the most recent two shared streams
            if s not in self._streams:
                if len(self._streams) >= 2:
                    self._streams.pop(next(iter(self._streams)))
                self._streams[s] = self.blob(self.m["streams"][s])
            return self._streams[s]

    def _part(self, p) -> bytes:
        if p["k"] == "lit":
            return self.stream(p["s"])[p["o"]:p["o"] + p["n"]]
        if p["k"] == "blob":
            return self.blob(p["b"])
        return self._tq_bytes(p)

    def emit(self, plan: dict, out, plain: bool = False):
        """Write the file a plan describes. plain=True writes the contents of an
        unwrapped compressed file (e.g. a Blender-compressed .blend) without
        recompressing them."""
        h = plan.get("h")
        if h == "zip":
            return self._emit_zip(plan, out)
        if h == "blend":
            return self._emit_blend(plan, out)
        if h == "wrap":
            if plain:
                return self.emit(plan["inner"], out)
            fw = _FrameWriter(self, plan, out)
            self.emit(plan["inner"], fw)
            return fw.close()
        parts = plan["parts"]
        if self.parts_pool is None or len(parts) < 2:
            for p in parts:
                out.write(self._part(p))
            return
        q: deque = deque()
        for p in parts:
            q.append(self.parts_pool.submit(self._part, p))
            if len(q) > self._LOOKAHEAD:
                out.write(q.popleft().result())
        while q:
            out.write(q.popleft().result())

    def _blobs_ahead(self, ids):
        """Decoded blobs in order, decoding a few ahead on worker threads."""
        if self.parts_pool is None:
            for i in ids:
                yield self.blob(i)
            return
        q: deque = deque()
        for i in ids:
            q.append(self.parts_pool.submit(self.blob, i))
            if len(q) > self._LOOKAHEAD:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()

    def _emit_blend(self, plan: dict, out):
        if plan.get("bh") not in _BLEND_BH:
            raise ValueError("damaged archive: unknown .blend block layout")
        st, li, _ = _BLEND_BH[plan["bh"]]
        hs = st.size
        kept: dict = {}                      # block size -> latest block a later one refers to
        out.write(base64.b64decode(plan["head"]))
        for seg in plan["segs"]:
            heads = self.blob(seg["heads"])
            route = np.frombuffer(self.blob(seg["route"]), "<u4").tolist()
            n = len(route)
            if n != seg["n"] or len(heads) != n * hs:
                raise ValueError("damaged archive: .blend block table")
            groups = list(self._blobs_ahead(seg["groups"]))
            pos = [0] * len(groups)
            bigs = seg["big"]
            big = self._blobs_ahead([e if isinstance(e, int) else e["b"] for e in bigs])
            bi = 0
            buf = bytearray()
            for k, g in enumerate(route):
                buf += heads[k * hs:(k + 1) * hs]
                ln = st.unpack_from(heads, k * hs)[li]
                if g == _BLEND_ROUTE_BIG:
                    data = next(big)
                    e = bigs[bi] if bi < len(bigs) else 0
                    bi += 1
                    if len(data) != ln:
                        raise ValueError("damaged archive: .blend block size")
                    if isinstance(e, dict):
                        if e.get("x"):
                            ref = kept.get(ln)
                            if ref is None:
                                raise ValueError("damaged archive: missing .blend reference block")
                            data = (np.frombuffer(data, np.uint8) ^ np.frombuffer(ref, np.uint8)).tobytes()
                        if e.get("k"):
                            kept[ln] = data
                    out.write(buf)
                    buf = bytearray()
                    out.write(data)
                    continue
                p = pos[g]
                if p + ln > len(groups[g]):
                    raise ValueError("damaged archive: .blend group size")
                buf += memoryview(groups[g])[p:p + ln]
                pos[g] = p + ln
                if len(buf) >= (8 << 20):
                    out.write(buf)
                    buf = bytearray()
            out.write(buf)
            if pos != [len(x) for x in groups] or next(big, None) is not None:
                raise ValueError("damaged archive: .blend segment")
        for p in plan.get("tail", []):
            out.write(self._part(p))

    def _tq_bytes(self, p) -> bytes:
        raw = memoryview(self.blob(p["b"]))
        (cnt,), o, pieces = struct.unpack_from("<I", raw, 0), 4, []
        for _ in range(cnt):
            (ln,) = struct.unpack_from("<I", raw, o)
            pieces.append(raw[o + 4:o + 4 + ln])
            o += 4 + ln

        def dec(piece):
            return np.asarray(QuantizedTensor.from_bytes(piece).decode())
        if self.chunk_pool is not None and cnt > 1:
            arrs = list(self.chunk_pool.map(dec, pieces))
        else:
            arrs = [dec(x) for x in pieces]
        a = np.concatenate(arrs) if arrs else np.zeros(0)
        if "z" in p:
            a[np.unpackbits(np.frombuffer(self.blob(p["z"]), np.uint8), count=a.size).astype(bool)] = 0
        if p["cols"] > 1:
            a = a.reshape(p["cols"], -1).T.ravel()
        return _from_float(a, p["dt"])

    def _emit_zip(self, plan, out):
        zw = zipfile.ZipFile(out, "w", allowZip64=True)
        for m in plan["members"]:
            zi = zipfile.ZipInfo(m["name"], date_time=tuple(m["dt"]))
            zi.compress_type, zi.external_attr = m["ct"], m["ea"]
            zi.internal_attr, zi.create_system = m["ia"], m["cs"]
            zi.comment = base64.b64decode(m["cm"])
            extra = base64.b64decode(m["ex"])
            buf = io.BytesIO()
            self.emit(m["plan"], buf)
            data = buf.getvalue()
            if plan.get("align") and zi.compress_type == zipfile.ZIP_STORED and data \
                    and len(data) < (1 << 31):
                try:
                    fnb = m["name"].encode("ascii")
                except UnicodeEncodeError:
                    fnb = m["name"].encode("utf-8")
                at = zw.fp.tell() + 30 + len(fnb) + len(extra) + 4
                padn = (-at) % 64
                extra += struct.pack("<HH", 0x4246, padn) + b"Z" * padn
            zi.extra = extra
            zw.writestr(zi, data, compress_type=zi.compress_type)
        zw.comment = base64.b64decode(plan.get("comment", ""))
        zw.close()


def unpack(archive: str, out: str | None = None, verify: bool = True, verbose: bool = True,
           threads: int = 0, plain: bool = False) -> str:
    """Restore a .tqz archive. Returns the output path. plain=True restores
    unwrapped compressed files (e.g. Blender-compressed .blend files) with
    their contents uncompressed, which needs no particular zstd version."""
    ar = Archive(archive, threads)
    m = ar.m
    try:
        if m["kind"] == "file":
            ent = m["entries"][0]
            dest = out or ent["path"]
            if os.path.isdir(dest) or dest.endswith(("/", os.sep)):
                dest = os.path.join(dest, ent["path"])
            targets = [(ent, dest)]
        else:
            root = out or m["root"]
            os.makedirs(root, exist_ok=True)
            for dname in m.get("dirs", []):
                d = os.path.join(root, *dname.split("/"))
                if not _inside(d, root):        # e.g. a link already in the destination
                    raise ValueError(f"refusing to write outside {root}: {dname}")
                os.makedirs(d, exist_ok=True)
            targets = [(e, os.path.join(root, *e["path"].split("/"))) for e in m["entries"]]
        written = {}
        for idx, (ent, dest) in enumerate(targets):
            if m["kind"] == "dir" and not _inside(dest, root):
                raise ValueError(f"refusing to write outside {root}: {ent['path']}")
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
            if "same" in ent:
                src_ent = m["entries"][ent["same"]]
                src_dest = written.get(ent["same"])
                with open(dest, "wb") as fo:
                    if src_dest:
                        with open(src_dest, "rb") as fi:
                            while chunk := fi.read(64 << 20):
                                fo.write(chunk)
                    else:
                        ar.emit(src_ent["plan"], fo, plain)
            else:
                plan = ent["plan"]
                check = verify and ent.get("exact") and plan.get("h") in EXACT_PLANS
                want = plan["isha"] if plain and plan.get("h") == "wrap" else ent["sha256"]
                with open(dest, "w+b") as fo:
                    sink = _HashingWriter(fo) if check else fo
                    ar.emit(plan, sink, plain)
                written[idx] = dest
                if check and sink.h.hexdigest() != want:
                    raise RuntimeError(f"checksum mismatch for {ent['path']}")
            try:                                # permission bits only: never setuid/setgid/sticky
                os.chmod(dest, int(ent.get("mode", 0o644)) & 0o777)
                os.utime(dest, (float(ent["mtime"]), float(ent["mtime"])))
            except (OSError, KeyError, TypeError, ValueError, OverflowError):
                pass
            if verbose:
                tag = "exact" if ent.get("exact") or ("same" in ent and m["entries"][ent["same"]].get("exact")) \
                    else "approx (TurboQuant)"
                print(f"  {ent['path']}  {tag}", file=sys.stderr)
        return targets[0][1] if m["kind"] == "file" else (out or m["root"])
    finally:
        ar.close()


def info(archive: str) -> dict:
    ar = Archive(archive, threads=1)
    m = ar.m
    ar.close()
    size = os.path.getsize(archive)
    total = sum(e["size"] for e in m["entries"])
    print(f"{archive}: {m['tool']}, {len(m['entries'])} file(s), "
          f"{_human(total)} -> {_human(size)} ({total / max(size, 1):.2f}x)")
    print(f"options: {m['options']}")
    for e in m["entries"]:
        desc = "duplicate" if "same" in e else _describe(e["plan"])
        print(f"  {e['path']:<50} {_human(e['size']):>10}  {desc}")
    return m


def scan(path: str, ai_weights=None):
    data, mm, f = _read_input(path)
    try:
        if len(data) < 2048:
            print("file too small to segment")
            return []
        segs = segment(data, LightAI.load(ai_weights))
        print(f"{path}: {len(data)} bytes, format: {_detect(data, path)}")
        for a, b, lab, p in segs:
            print(f"  {a:>12} – {b:<12} {lab:<11} confidence {p:.2f}")
        return segs
    finally:
        if mm is not None:
            mm.close()
            f.close()


# ############################################################################
#  Part 3 of 4: The local interface (server, inspection, verification)
# ############################################################################


GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
              9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
              15: "Q8_K", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 30: "BF16"}
CLASS_NAMES = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "pcm16": "16-bit audio",
               "text": "text", "binary": "other binary", "compressed": "already compressed"}
MAP_MAX_WINDOWS = 20000          # beyond this the file map is sampled
PARTS_PER_FILE = 400             # parts listed per file in results


# ════════════════════════════════════════════════════════════════════════════
#  Session state
# ════════════════════════════════════════════════════════════════════════════

class Item:
    def __init__(self, name: str, kind: str, path: str, source: str, root: str):
        self.id = uuid.uuid4().hex[:12]
        self.name, self.kind, self.path, self.source, self.root = name, kind, path, source, root
        self.created = time.time()
        self.ready = source == "path"
        self.is_archive = False
        self.inspect: dict | None = None
        self.check: dict | None = None          # last check/unpack result
        self.archive: str | None = None         # last .tqz written
        self.restored: str | None = None        # last restored file/folder
        self.busy = False
        self.job_id: str | None = None          # the running job, if any

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind, "source": self.source,
                "path": self.path if self.source == "path" else None, "ready": self.ready,
                "is_archive": self.is_archive, "has_check": self.check is not None,
                "busy": self.busy, "job": self.job_id if self.busy else None}


class Job:
    def __init__(self, item: Item, kind: str):
        self.id = uuid.uuid4().hex[:12]
        self.item, self.kind = item, kind
        self.state, self.stage, self.detail = "running", "Starting", ""
        self.progress: float | None = None
        self.started, self.finished = time.time(), None
        self.result, self.error = None, None
        self.watch_file: str | None = None      # archive being written, for live size

    def public(self) -> dict:
        d = {"id": self.id, "item": self.item.id, "kind": self.kind, "state": self.state,
             "stage": self.stage, "detail": self.detail, "progress": self.progress,
             "elapsed": round((self.finished or time.time()) - self.started, 2)}
        if self.watch_file and self.state == "running":
            try:
                d["written"] = os.path.getsize(self.watch_file)
            except OSError:
                pass
        if self.state == "done":
            d["result"] = self.result
        if self.state == "error":
            d["error"] = self.error
        return d


class App:
    def __init__(self, workdir: str, threads: int = 0):
        self.workdir, self.threads = workdir, threads
        self.token = secrets.token_urlsafe(24)
        self.items: dict[str, Item] = {}
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    # items ──────────────────────────────────────────────────────────────
    def new_upload(self, name: str, kind: str) -> Item:
        name = _safe_name(name) or "upload"
        root = os.path.join(self.workdir, uuid.uuid4().hex[:12])
        src = os.path.join(root, "src")
        os.makedirs(src)
        path = os.path.join(src, name)
        if kind == "dir":
            os.makedirs(path)
        it = Item(name, kind, path, "upload", root)
        with self.lock:
            self.items[it.id] = it
        return it

    def open_path(self, path: str) -> Item:
        path = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
        if not os.path.exists(path):
            raise ValueError(f"No such file or folder: {path}")
        kind = "dir" if os.path.isdir(path) else "file"
        root = os.path.join(self.workdir, uuid.uuid4().hex[:12])
        os.makedirs(root)
        # a drive or share root ('E:\', '/') has no name; never let the name be a path
        it = Item(_root_name(path), kind, path, "path", root)
        it.is_archive = kind == "file" and _is_tqz(path)
        with self.lock:
            self.items[it.id] = it
        return it

    def put_file(self, it: Item, rel: str, stream, length: int, mtime: float | None = None):
        if it.ready:
            raise ValueError("item is already complete")
        if it.kind == "file":
            dest = it.path
        else:
            rel = rel.replace("\\", "/") if os.name == "nt" else rel
            parts = [p for p in rel.split("/") if p not in ("", ".")]
            if not parts or any(p == ".." for p in parts):
                raise ValueError("bad relative path")
            names = [_safe_name(p) for p in parts]
            if not all(names):
                raise ValueError("bad relative path")
            dest = os.path.join(it.path, *names)
            if not os.path.abspath(dest).startswith(os.path.abspath(it.path) + os.sep):
                raise ValueError("bad relative path")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        left = length
        with open(dest, "wb") as f:
            while left > 0:
                chunk = stream.read(min(left, 1 << 20))
                if not chunk:
                    raise ValueError("upload ended early")
                f.write(chunk)
                left -= len(chunk)
        if mtime is not None:                   # as the browser reported it (File.lastModified)
            os.utime(dest, (mtime, mtime))

    def finish_upload(self, it: Item):
        it.ready = True
        it.is_archive = it.kind == "file" and _is_tqz(it.path)

    def remove(self, it: Item):
        with self.lock:
            self.items.pop(it.id, None)
        shutil.rmtree(it.root, ignore_errors=True)

    # jobs ───────────────────────────────────────────────────────────────
    def start(self, it: Item, kind: str, params: dict) -> Job:
        with self.lock:
            if it.busy:
                raise ValueError("this item is already being processed")
            if not it.ready:
                raise ValueError("upload not finished")
            it.busy = True
            job = Job(it, kind)
            it.job_id = job.id
            self.jobs[job.id] = job
            self._prune_jobs()
        fn = {"inspect": self._inspect, "check": self._check, "unpack": self._unpack}[kind]

        def run():
            try:
                job.result = fn(it, job, params)
                job.state = "done"
            except Exception as e:  # reported to the interface
                job.error = f"{type(e).__name__}: {e}"
                job.state = "error"
                if not isinstance(e, ValueError):   # expected refusals need no traceback
                    traceback.print_exc()
            finally:
                job.finished = time.time()
                it.busy = False
        threading.Thread(target=run, daemon=True).start()
        return job

    def _prune_jobs(self, keep: int = 64):
        """Forget finished jobs beyond the newest `keep` (results live on items)."""
        done = [j for j in self.jobs.values() if j.state != "running"]
        for j in sorted(done, key=lambda j: j.started)[:max(0, len(done) - keep)]:
            self.jobs.pop(j.id, None)

    def _inspect(self, it: Item, job: Job, params: dict) -> dict:
        if it.kind == "dir":
            job.stage = "Reading folder"
            files = []
            for r, ds, fs in os.walk(it.path):
                ds.sort()
                for f in sorted(fs):
                    p = os.path.join(r, f)
                    if os.path.isfile(p) and not os.path.islink(p):
                        with open(p, "rb") as fh:
                            head = fh.read(16)
                        size = os.path.getsize(p)
                        files.append({"path": os.path.relpath(p, it.path).replace(os.sep, "/"),
                                      "size": size, "format": _fmt_label(_detect_head(head, f, size), f)})
            res = {"kind": "dir", "files": files, "count": len(files),
                   "size": sum(f["size"] for f in files)}
        elif it.is_archive:
            job.stage = "Reading archive"
            res = archive_summary(it.path)
        else:
            res = inspect_file(it.path, job)
        it.inspect = res
        return res

    @staticmethod
    def check_settings(params: dict) -> dict:
        mode = params.get("mode", "default")
        level = params.get("level", "normal")
        try:
            quality = float(params.get("quality", 0.03))
        except (TypeError, ValueError):
            raise ValueError("quality must be a number")
        if mode not in ("default", "aggressive", "lossless"):
            raise ValueError("mode must be default, aggressive or lossless")
        if level not in ("fast", "normal", "max"):
            raise ValueError("level must be fast, normal or max")
        if not 0.001 <= quality <= 0.5:
            raise ValueError("quality must be between 0.1% and 50%")
        return {"mode": mode, "quality": quality, "level": level}

    def _check(self, it: Item, job: Job, params: dict) -> dict:
        mode, quality, level = params["mode"], params["quality"], params["level"]
        # the test archive (at most about the input's size), a full restored copy,
        # and the unwrapped contents of zstd files while they are packed
        _need_space(it.root, 2 * _tree_size(it.path) + _unwrap_space(it.path) + (16 << 20), "a check")
        out_dir = os.path.join(it.root, "out")
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir)
        arc = os.path.join(out_dir, it.name + ".tqz")
        _must_be_inside(arc, it.root)

        def progress(i, n, rel):
            job.progress = i / max(n, 1) if n > 1 else None
            job.detail = rel if n > 1 else ""
        opts = Options(quality=quality, lossless=mode == "lossless",
                              aggressive=mode == "aggressive", level=level,
                              threads=self.threads, verbose=False, progress=progress)
        job.stage, job.watch_file = "Packing", arc
        t0 = time.time()
        manifest = pack(it.path, arc, opts)
        t_pack = time.time() - t0
        job.watch_file, job.progress, job.detail = None, None, ""

        job.stage = "Unpacking"
        rest_dir = os.path.join(it.root, "restored")
        shutil.rmtree(rest_dir, ignore_errors=True)
        os.makedirs(rest_dir)
        target = os.path.join(rest_dir, it.name)
        _must_be_inside(target, rest_dir, strict=True)
        t1 = time.time()
        restored = unpack(arc, target, verify=True, verbose=False, threads=self.threads)
        t_unpack = time.time() - t1

        job.stage = "Verifying"
        result = verify(it, manifest, restored, quality, job)
        result["settings"] = {"mode": mode, "quality": quality, "level": level}
        result["timing"] = {"pack": round(t_pack, 2), "unpack": round(t_unpack, 2)}
        result["archive"] = {"name": os.path.basename(arc), "size": os.path.getsize(arc)}
        it.archive, it.restored, it.check = arc, restored, result
        return result

    def _unpack(self, it: Item, job: Job, params: dict) -> dict:
        rest_dir = os.path.join(it.root, "restored")
        shutil.rmtree(rest_dir, ignore_errors=True)
        os.makedirs(rest_dir)
        ar = Archive(it.path, threads=1)        # refuses archives with unsafe paths
        m = ar.m
        ar.close()
        _need_space(rest_dir, sum(int(e.get("size", 0)) for e in m["entries"]) + (16 << 20), "unpacking")
        target = os.path.join(rest_dir, m["entries"][0]["path"]) if m["kind"] == "file" \
            else os.path.join(rest_dir, m["root"])
        _must_be_inside(target, rest_dir, strict=True)
        job.stage = "Unpacking and checking checksums"
        t0 = time.time()
        restored = unpack(it.path, target, verify=True, verbose=False, threads=self.threads)
        files = []
        for e in m["entries"]:
            src = m["entries"][e["same"]] if "same" in e else e
            files.append({"path": e["path"], "size": e["size"],
                          "exact": bool(src.get("exact")),
                          "verified": bool(src.get("exact")) and src.get("plan", {}).get("h") in EXACT_PLANS,
                          "method": "duplicate of " + src["path"] if "same" in e else _describe(e["plan"])})
        it.restored = restored
        it.check = {"kind": "unpack", "files": files, "seconds": round(time.time() - t0, 2),
                    "restored_name": os.path.basename(restored.rstrip(os.sep)),
                    "restored_is_dir": os.path.isdir(restored)}
        return it.check


# ════════════════════════════════════════════════════════════════════════════
#  Inspection
# ════════════════════════════════════════════════════════════════════════════

def _safe_name(name: str) -> str:
    """One path component from the browser, kept as close to the original as
    this system allows ('' if unusable). Dot-files keep their dot. On Windows,
    characters it forbids become '_' and trailing dots/spaces go."""
    name = str(name).replace("\x00", "")
    if os.name == "nt":
        name = name.replace("\\", "/").rsplit("/", 1)[-1]
        name = "".join("_" if c in '<>:"|?*' or ord(c) < 32 else c for c in name).rstrip(". ")
    else:
        name = name.rsplit("/", 1)[-1]
    if len(name.encode("utf-8", "surrogatepass")) > 255:      # most filesystems' limit
        stem, ext = os.path.splitext(name)
        while len((stem + ext).encode("utf-8", "surrogatepass")) > 255 and stem:
            stem = stem[:-1]
        name = stem + ext
    return "" if name in ("", ".", "..") else name


def _tree_size(path: str) -> int:
    if not os.path.isdir(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs
               if os.path.isfile(os.path.join(r, f)) and not os.path.islink(os.path.join(r, f)))


def _unwrap_space(path: str) -> int:
    """Largest uncompressed size among zstd files under `path`, from the frame
    headers (they are unwrapped to a temporary file one at a time)."""
    paths = [path] if not os.path.isdir(path) else \
        [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs]
    most = 0
    for p in paths:
        try:
            with open(p, "rb") as f:
                if f.read(4) != b"\x28\xb5\x2f\xfd" or _zstd is None:
                    continue
            data, fh, _ = _open_map(p)
            try:
                total = 0
                for k, o, n in _zstd_frames(data):
                    if k == "z":
                        cs = _zstd.get_frame_parameters(bytes(data[o:o + 18])).content_size
                        total += 8 * n if cs == _zstd.CONTENTSIZE_UNKNOWN else cs   # size not recorded
                most = max(most, total)
            finally:
                data.close()
                fh.close()
        except (OSError, ValueError, _Fallback, _zstd.ZstdError if _zstd else ValueError):
            continue
    return max(most, 0)


def _need_space(folder: str, need: int, what: str) -> None:
    """Fail fast, before a long job, if the work folder's disk is too small."""
    free = shutil.disk_usage(folder).free
    if free < need:
        raise ValueError(f"not enough free space for {what}: it needs about {_human(need)} and only "
                         f"{_human(free)} is free in {folder}. Start Optima with --workdir on a bigger disk.")


def _must_be_inside(path: str, folder: str, strict: bool = False) -> None:
    """Guard for every path the interface writes to (strict: not the folder itself)."""
    if not _inside(path, folder) or (strict and os.path.realpath(path) == os.path.realpath(folder)):
        raise ValueError(f"refusing to write to {path}: it is outside the work folder")


def _is_tqz(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            if f.read(4) != MAGIC:
                return False
            f.seek(-_FOOTER.size, os.SEEK_END)
            return _FOOTER.unpack(f.read(_FOOTER.size))[2] == MAGIC
    except (OSError, struct.error):
        return False


def _detect_head(head: bytes, name: str, size: int) -> str:
    """The packer's format detection from the first 16 bytes plus the file size."""
    if head[:4] == MAGIC:
        return "tqz"
    fmt = _detect(head.ljust(16, b"\0"), name) if size >= 16 else "generic"
    if fmt not in ("generic", "safetensors"):
        return fmt
    if size >= 10 and head[8:9] == b"{":
        hl = struct.unpack("<Q", head[:8])[0]
        if 2 <= hl <= (100 << 20) and 8 + hl <= size:
            return "safetensors"
    return "generic"


def _fmt_label(fmt: str, name: str) -> str:
    if fmt == "tqz":
        return "Optima archive"
    if fmt == "zip":
        low = name.lower()
        if low.endswith((".pt", ".pth", ".ckpt", ".bin")):
            return "PyTorch checkpoint"
        if low.endswith(".npz"):
            return "NumPy archive"
        return "ZIP"
    if fmt == "zstd":
        return "Blender file (compressed)" if name.lower().endswith((".blend", ".blend1", ".blend2")) \
            else "zstd-compressed data"
    return {"safetensors": "safetensors", "gguf": "GGUF model", "npy": "NumPy array", "glb": "glTF binary",
            "wav": "WAV audio", "blend": "Blender file"}.get(fmt, "other data")


def _open_map(path: str):
    size = os.path.getsize(path)
    if size == 0:
        return b"", None, None
    f = open(path, "rb")
    return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), f, size


def inspect_file(path: str, job: Job | None = None) -> dict:
    name = os.path.basename(path)
    size = os.path.getsize(path)
    data, f, _ = _open_map(path)
    try:
        if job:
            job.stage = "Hashing"
        h = hashlib.sha256()
        step = 64 << 20
        for i in range(0, size, step):
            h.update(data[i:i + step])
            if job:
                job.progress = min(1.0, (i + step) / max(size, 1)) * 0.3
        fmt = _detect(data, name) if size >= 16 else "generic"
        if job:
            job.stage, job.progress = "Reading structure", 0.3
        try:
            structure = describe_structure(data, fmt, name)
        except Exception as e:      # malformed: the packer treats it as unknown data
            structure = {"format": fmt, "summary": [["Note", f"could not parse ({e})"]], "regions": []}
            fmt = "generic"
        if job:
            job.stage = "Mapping contents with the light AI"
        segs, sampled = file_map(data, job)
        by_class: dict[str, int] = {}
        for s in segs:
            by_class[s["label"]] = by_class.get(s["label"], 0) + s["end"] - s["start"]
        return {"kind": "file", "name": name, "size": size, "sha256": h.hexdigest(),
                "format": fmt, "format_label": structure.get("label") or _fmt_label(fmt, name),
                "structure": structure, "segments": segs, "map_sampled": sampled,
                "by_class": by_class}
    finally:
        if f is not None:
            data.close()
            f.close()


def file_map(data, job: Job | None = None):
    """Light-AI segment map; sampled evenly for very large files."""
    n = len(data)
    if n < 2048:
        return [], False
    ai = LightAI.load()
    W = WINDOW
    nwin = -(-n // W)
    if nwin <= MAP_MAX_WINDOWS:
        segs = segment(data, ai)
        out = [{"start": a, "end": b, "label": lab, "conf": round(p, 3)} for a, b, lab, p in segs]
        return out, False
    idx = np.linspace(0, nwin - 1, MAP_MAX_WINDOWS).astype(np.int64)
    starts = [int(i) * W for i in idx]
    bounds = [min(s + W, n) for s in starts]
    feats = window_features(data, starts, bounds)
    lab, prob, _ = ai.predict(feats)
    edges = [0] + [(starts[i] + starts[i + 1]) // 2 for i in range(len(starts) - 1)] + [n]
    out = []
    for i, (l, p) in enumerate(zip(lab, prob)):
        c = CLASSES[l]
        if out and out[-1]["label"] == c:
            out[-1]["end"] = edges[i + 1]
            out[-1]["conf"] = round(min(out[-1]["conf"], float(p)), 3)
        else:
            out.append({"start": edges[i], "end": edges[i + 1], "label": c, "conf": round(float(p), 3)})
    return out, True


_BLEND_IDS = {  # data-block codes -> (one, many), as Blender's interface names them
    "OB": ("object", "objects"), "ME": ("mesh", "meshes"), "MA": ("material", "materials"),
    "IM": ("image", "images"), "TE": ("texture", "textures"), "KE": ("shape key set", "shape key sets"),
    "AC": ("action", "actions"), "NT": ("node group", "node groups"), "GR": ("collection", "collections"),
    "AR": ("armature", "armatures"), "CU": ("curve", "curves"), "CV": ("hair curves", "hair curves"),
    "CA": ("camera", "cameras"), "LA": ("light", "lights"), "WO": ("world", "worlds"),
    "SC": ("scene", "scenes"), "TX": ("text", "texts"), "SO": ("sound", "sounds"),
    "MC": ("movie clip", "movie clips"), "VO": ("volume", "volumes"), "PT": ("point cloud", "point clouds"),
    "GP": ("grease pencil", "grease pencils"), "GD": ("grease pencil", "grease pencils"),
    "BR": ("brush", "brushes"), "PA": ("particle system", "particle systems"), "LT": ("lattice", "lattices"),
    "MB": ("metaball", "metaballs"), "LP": ("light probe", "light probes"), "SK": ("speaker", "speakers"),
    "VF": ("font", "fonts"), "LS": ("line style", "line styles"), "CF": ("cache file", "cache files")}
_BLEND_OWNER = {c: one[0].upper() + one[1:] for c, (one, _) in _BLEND_IDS.items()}
_BLEND_OWNER.update({"KE": "Shape key", "CV": "Hair", "PA": "Particle", "SN": "Interface", "WM": "Interface",
                     "WS": "Interface", "DNA1": "Type definitions", "TEST": "Thumbnail", "REND": "Settings",
                     "GLOB": "Settings", "USER": "Settings"})


class _ChunkReader:
    """Sequential reads over an iterator of byte chunks (a mapped file, or the
    frames of a zstd file as they are decompressed)."""

    def __init__(self, chunks):
        self.it, self.buf, self.p, self.off = iter(chunks), b"", 0, 0

    def _more(self) -> bool:
        while self.p >= len(self.buf):
            try:
                self.buf, self.p = next(self.it), 0
            except StopIteration:
                return False
        return True

    def read(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n and self._more():
            k = min(n - len(out), len(self.buf) - self.p)
            out += self.buf[self.p:self.p + k]
            self.p += k
        self.off += len(out)
        return bytes(out)

    def skip(self, n: int) -> int:
        done = 0
        while done < n and self._more():
            k = min(n - done, len(self.buf) - self.p)
            self.p += k
            done += k
        self.off += done
        return done


def _zstd_chunks(d, frames):
    dec = _zstd.ZstdDecompressor()
    for kind, o, ln in frames:
        if kind == "z":
            yield dec.decompressobj().decompress(bytes(d[o:o + ln]))


def _blend_stats(chunks, max_regions: int = 40) -> dict:
    """Read a .blend from start to its ENDB block, keeping only counts and the
    largest blocks. Raises ValueError if it is damaged or cut short."""
    r = _ChunkReader(chunks)
    head = r.read(12)
    if head[7:9].isdigit():             # Blender 5.0+ headers are 17 bytes
        head += r.read(5)
    hl, fmt = _blend_layout(head.ljust(17, b"\0"))
    st, li, si = _BLEND_BH[fmt]
    ver = head[13:17].decode() if hl == 17 else head[9:12].decode()
    ver = f"{int(ver[:-2])}.{int(ver[-2:])}"
    ids, owner_bytes, packed, big = {}, {}, [0, 0], []
    blocks, total, owner = 0, 0, "Settings"
    while True:
        at = r.off
        h = r.read(st.size)
        if len(h) < st.size:
            raise ValueError("the file ends before its ENDB block")
        t = st.unpack(h)
        code, ln = t[0], t[li]
        if ln < 0:
            raise ValueError("damaged block length")
        blocks += 1
        total += ln
        c = code.rstrip(b"\0").decode("latin-1")
        if code == b"ENDB":
            break
        if c != "DATA":
            if c in _BLEND_IDS:
                ids[c] = ids.get(c, 0) + 1
            owner = _BLEND_OWNER.get(c, "Other")
        head4 = r.read(min(4, ln))
        if ln >= 1024 and head4.startswith(_COMPRESSED_MAGIC):
            packed[0] += 1
            packed[1] += ln
        if r.skip(ln - len(head4)) < ln - len(head4):
            raise ValueError("the file ends inside a block")
        what = f"{owner} data" + (" (packed file)" if ln >= 1024 and head4.startswith(_COMPRESSED_MAGIC) else "")
        owner_bytes[what] = owner_bytes.get(what, 0) + ln
        if ln >= BLEND_BIG:
            big.append({"name": what, "start": at, "end": at + st.size + ln,
                        "type": f"{t[4]:,} × {ln // t[4]:,}-byte records" if t[4] > 1 and ln % t[4] == 0
                        else "raw array"})
    big.sort(key=lambda x: x["start"] - x["end"])
    return {"version": ver, "pointer": 4 if "I" in fmt else 8, "blocks": blocks, "payload": total,
            "ids": ids, "owners": owner_bytes, "packed": packed, "end": r.off,
            "regions": sorted(big[:max_regions], key=lambda x: x["start"])}


def _blend_summary(s: dict) -> list:
    top = sorted(s["ids"].items(), key=lambda kv: -kv[1])[:5]
    share = sorted(s["owners"].items(), key=lambda kv: -kv[1])[:3]
    rows = [["Saved by", f"Blender {s['version']}"], ["Blocks", f"{s['blocks']:,}"]]
    if top:
        rows.append(["Contents", " · ".join(f"{n:,} {_BLEND_IDS[c][n != 1]}" for c, n in top)])
    if share and s["payload"]:
        rows.append(["Most of the size", " · ".join(f"{w} {b / s['payload']:.0%}" for w, b in share)])
    if s["packed"][0]:
        rows.append(["Packed files", f"{s['packed'][0]:,} ({_human(s['packed'][1])}, already compressed, kept as is)"])
    return rows


def _zstd_rebuild_probe(d, frames) -> tuple:
    """Quick test: does this computer rebuild a few of the frames exactly?"""
    zidx = [i for i, f in enumerate(frames) if f[0] == "z"]
    if not zidx:
        return False, None
    ck, cs = _zstd_settings(bytes(d[frames[zidx[0]][1]:frames[zidx[0]][1] + 5]))
    dec = _zstd.ZstdDecompressor()
    pick = sorted(zidx, key=lambda i: -frames[i][2])[:2] + zidx[:1]
    level = None
    for n, i in enumerate(dict.fromkeys(pick)):
        o, ln = frames[i][1], frames[i][2]
        want = bytes(d[o:o + ln])
        raw = dec.decompressobj().decompress(want)
        levels = (level,) if level is not None else (3, 1, 2, *range(4, 20))
        level = next((lv for lv in levels if _zstd_redo(lv, ck, cs, raw) == want), None)
        if level is None:
            return False, None
    return True, level


def describe_structure(d, fmt: str, name: str) -> dict:
    """Human-readable layout: summary rows and named byte regions."""
    regions, summary = [], []
    if fmt == "blend":
        s = _blend_stats([d])
        summary = [*_blend_summary(s)[:1], ["Compression", "none (Optima packs it directly)"],
                   *_blend_summary(s)[1:]]
        return {"format": fmt, "label": "Blender file", "summary": summary, "regions": s["regions"]}
    if fmt == "zstd":
        frames = _zstd_frames(d)
        if _zstd is None:
            return {"format": fmt, "label": "zstd-compressed data", "regions": [],
                    "summary": [["Note", "install the zstandard package to look inside and unwrap it"]]}
        first = next(_zstd_chunks(d, frames[:1]), b"")
        blend = first[:7] == b"BLENDER"
        ok, _ = _zstd_rebuild_probe(d, frames)
        nz = sum(1 for f in frames if f[0] == "z")
        if blend:
            s = _blend_stats(_zstd_chunks(d, frames))
            rows = _blend_summary(s)
            summary = [rows[0], ["Compression", f"zstd, by Blender ({_human(s['end'])} unpacked)"], *rows[1:]]
        else:
            summary = [["Compression", f"zstd ({nz:,} frame{'s' if nz != 1 else ''})"]]
        summary.append(["Optima here", "packs what's inside, restores the exact file" if ok else
                        "stores it as is: this computer's zstd can't rebuild it exactly" +
                        (" (save it uncompressed in Blender for a far smaller archive)" if blend else "")])
        return {"format": fmt, "label": "Blender file (compressed)" if blend else "zstd-compressed data",
                "summary": summary, "regions": []}
    if fmt == "safetensors":
        hl = struct.unpack("<Q", bytes(d[:8]))[0]
        hdr = json.loads(bytes(d[8:8 + hl]))
        base = 8 + hl
        regions.append({"name": "header (JSON)", "start": 0, "end": base, "type": "header"})
        ts = sorted(((v["data_offsets"][0], k, v) for k, v in hdr.items() if k != "__metadata__"),
                    key=lambda t: t[0])
        for off, k, v in ts:
            regions.append({"name": k, "start": base + v["data_offsets"][0], "end": base + v["data_offsets"][1],
                            "type": v["dtype"], "shape": v.get("shape")})
        summary = [["Tensors", len(ts)], ["Header", f"{hl:,} bytes"]]
        meta = hdr.get("__metadata__")
        if isinstance(meta, dict) and meta:
            summary.append(["Metadata", ", ".join(f"{k}={v}" for k, v in list(meta.items())[:4])])
    elif fmt == "gguf":
        start, ts = _gguf_layout(d)
        regions.append({"name": "header, metadata and tensor index", "start": 0, "end": start, "type": "header"})
        for i, (off, tname, dims, typ) in enumerate(ts):
            end = start + ts[i + 1][0] if i + 1 < len(ts) else len(d)
            regions.append({"name": tname, "start": start + off, "end": end,
                            "type": GGML_TYPES.get(typ, f"type {typ}"), "shape": dims})
        quant = sum(1 for t in ts if t[3] not in (0, 1, 28, 30))
        summary = [["Tensors", len(ts)], ["Already block-quantized", quant], ["Metadata + index", f"{start:,} bytes"]]
    elif fmt == "npy":
        ver = d[6]
        hl, st = (struct.unpack("<H", bytes(d[8:10]))[0], 10) if ver == 1 else (struct.unpack("<I", bytes(d[8:12]))[0], 12)
        import ast
        hdr = ast.literal_eval(bytes(d[st:st + hl]).decode("latin1"))
        regions = [{"name": "header", "start": 0, "end": st + hl, "type": "header"},
                   {"name": "array", "start": st + hl, "end": len(d), "type": str(hdr["descr"]),
                    "shape": list(hdr["shape"])}]
        summary = [["Data type", str(hdr["descr"])], ["Shape", " × ".join(map(str, hdr["shape"])) or "scalar"]]
    elif fmt == "zip":
        zf = zipfile.ZipFile(d if hasattr(d, "seekable") else __import__("io").BytesIO(bytes(d)))
        infos = zf.infolist()
        torch = any(z.filename.endswith("data.pkl") for z in infos)
        for z in infos[:2000]:
            regions.append({"name": z.filename, "start": z.header_offset, "end": z.header_offset + z.compress_size,
                            "type": "stored" if z.compress_type == 0 else "deflated", "size": z.file_size})
        summary = [["Members", len(infos)], ["Kind", "PyTorch checkpoint" if torch else
                   ("NumPy archive" if name.lower().endswith(".npz") else "ZIP")],
                   ["Uncompressed", f"{sum(z.file_size for z in infos):,} bytes"]]
    elif fmt == "glb":
        jl = struct.unpack("<I", bytes(d[12:16]))[0]
        gl = json.loads(bytes(d[20:20 + jl]))
        bs = 20 + jl + 8
        regions.append({"name": "header + JSON", "start": 0, "end": bs, "type": "header"})
        use: dict[int, list] = {}
        for a in gl.get("accessors", []):
            if "bufferView" in a:
                use.setdefault(a["bufferView"], []).append(a)
        images = {im.get("bufferView") for im in gl.get("images", [])}
        ctype = {5120: "int8", 5121: "uint8", 5122: "int16", 5123: "uint16", 5125: "uint32", 5126: "float32"}
        for i, v in enumerate(gl.get("bufferViews", [])):
            acc = use.get(i, [])
            t = "image" if i in images else (", ".join(sorted({f"{a.get('type', '')} {ctype.get(a.get('componentType'), '?')}" for a in acc})) or "data")
            regions.append({"name": f"bufferView {i}", "start": bs + v.get("byteOffset", 0),
                            "end": bs + v.get("byteOffset", 0) + v["byteLength"], "type": t})
        summary = [["Meshes", len(gl.get("meshes", []))], ["Accessors", len(gl.get("accessors", []))],
                   ["Images", len(gl.get("images", []))]]
    elif fmt == "wav":
        o, fmt_info = 12, None
        while o + 8 <= len(d):
            cid, cl = struct.unpack("<4sI", bytes(d[o:o + 8]))
            if cid == b"fmt ":
                af, ch, rate, _, _, bits = struct.unpack("<HHIIHH", bytes(d[o + 8:o + 24]))
                fmt_info = (af, ch, rate, bits)
            if cid == b"data" and fmt_info:
                regions.append({"name": "samples", "start": o + 8, "end": min(o + 8 + cl, len(d)),
                                "type": f"{fmt_info[3]}-bit {'float' if fmt_info[0] == 3 else 'PCM'}"})
                secs = cl / max(1, fmt_info[1] * fmt_info[3] // 8 * fmt_info[2])
                summary = [["Channels", fmt_info[1]], ["Sample rate", f"{fmt_info[2]:,} Hz"],
                           ["Bits", fmt_info[3]], ["Length", f"{secs:.1f} s"]]
            o += 8 + cl + (cl & 1)
    return {"format": fmt, "summary": summary, "regions": regions}


def archive_summary(path: str) -> dict:
    ar = Archive(path, threads=1)
    m = ar.m
    ar.close()
    files = []
    for e in m["entries"]:
        src = m["entries"][e["same"]] if "same" in e else e
        files.append({"path": e["path"], "size": e["size"], "exact": bool(src.get("exact")),
                      "method": "duplicate of " + src["path"] if "same" in e else _describe(e["plan"])})
    return {"kind": "archive", "tool": m.get("tool"), "options": m.get("options", {}),
            "content_kind": m["kind"], "root": m.get("root"), "files": files,
            "size": os.path.getsize(path), "original_size": sum(f["size"] for f in files)}


# ════════════════════════════════════════════════════════════════════════════
#  Independent verification (original vs restored, part by part)
# ════════════════════════════════════════════════════════════════════════════

VERIFY_CHUNK = 4 << 20           # elements compared at a time (bounded memory)
TARGET_SLACK = 1.1               # a part this close above target is a warning, not a failure


def _walk_parts(plan: dict, blobs: list) -> list:
    """(offset, length, part) for each part of a concatenation plan."""
    out, off = [], 0
    for p in plan.get("parts", []):
        if p["k"] == "lit":
            n = p["n"]
        elif p["k"] == "blob":
            n = blobs[p["b"]]["r"]
        else:
            n = p["n"] * _isz(p["dt"])
        out.append((off, n, p))
        off += n
    return out


def _compare_parts(a, b, plan: dict, blobs: list, quality: float, regions: list) -> dict:
    """Compare two byte buffers following the plan; returns rows and counters."""
    rows, exact_ok, exact_bad, approx, worst = [], 0, 0, 0, 0.0
    exact_bytes = approx_bytes = 0
    reg_starts = [r["start"] for r in regions]
    for off, n, p in _walk_parts(plan, blobs):
        if n == 0:
            continue
        label = _region_name(regions, reg_starts, off) or ("whole file" if off == 0 and n == len(a) else "")
        if p["k"] == "tq":
            sx = sd = mx = 0.0
            step = VERIFY_CHUNK * _isz(p["dt"])
            for o in range(off, off + n, step):     # chunks keep memory flat for GB tensors
                e = min(o + step, off + n)
                x = _to_float(a[o:e], p["dt"]).astype(np.float64)
                y = _to_float(b[o:e], p["dt"]).astype(np.float64)
                sx += float(np.dot(x, x))
                x -= y                               # x is now the error
                sd += float(np.dot(x, x))
                if x.size:
                    mx = max(mx, float(np.abs(x).max()))
                del x, y
            err = math.sqrt(sd) / (math.sqrt(sx) or 1.0)
            target = quality * TARGET_FACTOR.get(p.get("kind"), 1.0)
            worst = max(worst, err / target if target else 0)
            approx += 1
            approx_bytes += n
            rows.append({"label": label, "offset": off, "size": n, "how": "turboquant",
                         "dtype": p["dt"], "bits": p["bits"], "err": err, "target": target,
                         "max_abs": mx, "ok": err <= target,
                         "near": target < err <= target * TARGET_SLACK})
        else:
            same = all(a[o:min(o + (64 << 20), off + n)] == b[o:min(o + (64 << 20), off + n)]
                       for o in range(off, off + n, 64 << 20))
            exact_ok += same
            exact_bad += not same
            exact_bytes += n
            how = "stored" if p["k"] == "blob" and blobs[p["b"]]["c"] == "store" else "lossless"
            rows.append({"label": label, "offset": off, "size": n, "how": how, "ok": bool(same),
                         "codec": blobs[p["b"]]["c"] if p["k"] == "blob" else "shared stream",
                         "filter": blobs[p["b"]]["f"] if p["k"] == "blob" else ""})
    return {"rows": rows, "exact_ok": exact_ok, "exact_bad": exact_bad, "approx": approx,
            "worst_ratio": worst, "exact_bytes": exact_bytes, "approx_bytes": approx_bytes}


def _compare_whole(orig: str, rest: str, plan: dict) -> dict:
    """Byte-for-byte comparison for plans that restore the whole file exactly."""
    a, fa, _ = _open_map(orig)
    b, fb, _ = _open_map(rest)
    try:
        n = len(a)
        same = len(a) == len(b) and all(a[o:o + (64 << 20)] == b[o:o + (64 << 20)] for o in range(0, n, 64 << 20))
    finally:
        for m, fh in ((a, fa), (b, fb)):
            if fh is not None:
                m.close()
                fh.close()
    how = ("Blender layout" if plan["h"] == "blend" else
           "zstd rebuilt" + (" (Blender layout inside)" if plan["inner"].get("h") == "blend" else ""))
    return {"rows": [{"label": "whole file", "offset": 0, "size": n, "how": "lossless", "ok": bool(same),
                      "codec": how, "filter": ""}],
            "exact_ok": int(same), "exact_bad": int(not same), "approx": 0, "worst_ratio": 0.0,
            "exact_bytes": n, "approx_bytes": 0}


def _region_name(regions, starts, off):
    import bisect
    i = bisect.bisect_right(starts, off) - 1
    if 0 <= i < len(regions) and regions[i]["start"] <= off < regions[i]["end"]:
        return regions[i]["name"]
    return ""


def _opens(path: str, fmt: str) -> tuple[bool, str]:
    """Does the restored file still parse as its format?"""
    try:
        if fmt == "safetensors":
            with open(path, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hl))
            size = os.path.getsize(path)
            ok = all(8 + hl + v["data_offsets"][1] <= size for k, v in hdr.items() if k != "__metadata__")
            return ok, "header parses and every tensor is in range"
        if fmt == "gguf":
            data, f, _ = _open_map(path)
            try:
                start, ts = _gguf_layout(data)
                return all(start + t[0] <= len(data) for t in ts), f"{len(ts)} tensors indexed"
            finally:
                data.close()
                f.close()
        if fmt == "npy":
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            return True, f"loads as {arr.dtype} {tuple(arr.shape)}"
        if fmt == "zip":
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                return bad is None, "all member checksums valid" if bad is None else f"bad member {bad}"
        if fmt == "glb":
            with open(path, "rb") as f:
                magic, ver, length = struct.unpack("<4sII", f.read(12))
                jl = struct.unpack("<I", f.read(4))[0]
                f.read(4)
                json.loads(f.read(jl))
            return magic == b"glTF" and length == os.path.getsize(path), "header, length and JSON valid"
        if fmt == "wav":
            with wave.open(path) as w:
                return True, f"{w.getnchannels()} ch, {w.getframerate()} Hz, {w.getnframes():,} frames"
        if fmt in ("blend", "zstd"):
            data, f, size = _open_map(path)
            try:
                if fmt == "zstd":
                    frames = _zstd_frames(data)
                    chunks = _zstd_chunks(data, frames)
                    nz = sum(1 for fr in frames if fr[0] == "z")
                    if next(_zstd_chunks(data, frames[:1]), b"")[:7] != b"BLENDER":
                        n = sum(len(c) for c in chunks)     # not a .blend: every frame must decompress
                        return True, f"all {nz:,} zstd frames decompress ({_human(n)})"
                    s = _blend_stats(chunks)
                    return True, (f"Blender {s['version']}, all {nz:,} zstd frames decompress and "
                                  f"all {s['blocks']:,} blocks read to the end")
                s = _blend_stats([data])
                ok = s["end"] <= size
                return ok, f"Blender {s['version']}, all {s['blocks']:,} blocks read to the end"
            finally:
                if f is not None:
                    data.close()
                    f.close()
    except Exception as e:  # pragma: no cover - reported as a failed check
        return False, f"{type(e).__name__}: {e}"
    return True, "size matches"


def _target_check(n: int, near: int, bad: int) -> dict:
    """The checklist line for TurboQuant parts, worded exactly as measured."""
    if not near and not bad:
        return {"ok": True, "label": f"{n} TurboQuant part(s) within target"}
    if not bad:
        return {"ok": False, "warn": True, "label": f"{n - near} of {n} TurboQuant part(s) within target, "
                f"{near} slightly above (by less than {TARGET_SLACK - 1:.0%})"}
    return {"ok": False, "warn": True, "label": f"{bad + near} of {n} TurboQuant part(s) above target"}


def _opens_name(fmt: str, path: str) -> str:
    """'a Blender file', 'safetensors' ... for the 'Opens as ...' check line."""
    if fmt in ("blend", "zstd") and path.lower().endswith((".blend", ".blend1", ".blend2")):
        return "a Blender file"
    return "zstd data" if fmt == "zstd" else fmt


def _opens_quick(path: str, fmt: str) -> bool:
    """Does the original parse as `fmt`? (For zips only the index is read.)"""
    if fmt == "zip":
        try:
            with zipfile.ZipFile(path):
                return True
        except Exception:
            return False
    return _opens(path, fmt)[0]


def verify(it: Item, manifest: dict, restored: str, quality: float, job: Job) -> dict:
    blobs = manifest["blobs"]
    entries = manifest["entries"]
    report = {r[0].replace(os.sep, "/"): r for r in manifest["_report"]["rows"]}
    files, tot = [], {"exact_ok": 0, "exact_bad": 0, "approx": 0, "approx_bad": 0, "approx_near": 0,
                      "worst_ratio": 0.0, "exact_bytes": 0, "approx_bytes": 0, "opens_bad": 0, "size_bad": 0}
    for idx, e in enumerate(entries):
        job.progress = idx / max(len(entries), 1)
        job.detail = e["path"] if len(entries) > 1 else ""
        src_ent = entries[e["same"]] if "same" in e else e
        if it.kind == "file":
            orig, rest = it.path, restored
        else:
            orig = os.path.join(it.path, *e["path"].split("/"))
            rest = os.path.join(restored, *e["path"].split("/"))
        plan = src_ent["plan"]
        row = report.get(e["path"])
        fmt = plan.get("fmt", "generic")
        if fmt == "generic":            # e.g. lossless mode: check the format the file really has,
            with open(orig, "rb") as fh:    # if the original itself opens as that format
                seen = _detect_head(fh.read(16), e["path"], e["size"])
            fmt = seen if seen in ("safetensors", "gguf", "npy", "zip", "glb", "wav", "blend", "zstd") \
                and _opens_quick(orig, seen) else "generic"
        info = {"path": e["path"], "size": e["size"], "format": _fmt_label(fmt, e["path"]),
                "packed": round(row[2]) if row and row[2] else 0,
                "method": row[3] if row else "", "exact": bool(src_ent.get("exact")),
                "duplicate": "same" in e, "checks": [], "rows": []}
        size_bad = plan.get("h") in EXACT_PLANS and os.path.getsize(rest) != e["size"]
        if size_bad:
            info["checks"].append({"ok": False, "label": f"Size changed: {os.path.getsize(rest):,} bytes "
                                   f"instead of {e['size']:,}"})
        if plan.get("h") in ("blend", "wrap"):
            cmp = _compare_whole(orig, rest, plan)
        elif plan.get("h") == "cat":
            regions = []
            if it.kind == "file" and it.inspect and it.inspect.get("structure"):
                regions = it.inspect["structure"].get("regions", [])
                if not regions:          # unknown format: name parts by what the light AI saw
                    regions = [{"name": CLASS_NAMES.get(sg["label"], sg["label"]), "start": sg["start"],
                                "end": sg["end"]} for sg in it.inspect.get("segments", [])]
            elif fmt in ("safetensors", "gguf", "npy", "glb", "wav"):
                da, fa, _ = _open_map(orig)
                try:
                    regions = describe_structure(da, fmt, e["path"])["regions"]
                except Exception:
                    regions = []
                finally:
                    if fa:
                        da.close()
                        fa.close()
            a, fa, _ = _open_map(orig)
            b, fb, _ = _open_map(rest)
            try:
                cmp = _compare_parts(a, b, plan, blobs, quality, regions)
            finally:
                for m, fh in ((a, fa), (b, fb)):
                    if fh is not None:
                        m.close()
                        fh.close()
        else:  # rebuilt zip: compare member by member
            cmp = {"rows": [], "exact_ok": 0, "exact_bad": 0, "approx": 0, "worst_ratio": 0.0,
                   "exact_bytes": 0, "approx_bytes": 0}
            with zipfile.ZipFile(orig) as za, zipfile.ZipFile(rest) as zb:
                for mem in plan["members"]:
                    x, y = za.read(mem["name"]), zb.read(mem["name"])
                    if mem["plan"].get("h") == "zip":
                        same = x == y
                        sub = {"rows": [{"label": mem["name"], "offset": 0, "size": len(x),
                                         "how": "lossless" if same else "nested", "ok": True}],
                               "exact_ok": int(same), "exact_bad": 0, "approx": int(not same),
                               "worst_ratio": 0.0, "exact_bytes": len(x) if same else 0,
                               "approx_bytes": 0 if same else len(x)}
                    else:
                        sub = _compare_parts(x, y, mem["plan"], blobs, quality, [])
                        for r in sub["rows"]:
                            r["label"] = mem["name"] + (f" @ {r['offset']:,}" if r["offset"] else "")
                    for k in ("exact_ok", "exact_bad", "approx", "exact_bytes", "approx_bytes"):
                        cmp[k] += sub[k]
                    cmp["worst_ratio"] = max(cmp["worst_ratio"], sub["worst_ratio"])
                    cmp["rows"] += sub["rows"]
        tq_rows = [r for r in cmp["rows"] if r["how"] == "turboquant"]
        approx_near = sum(1 for r in tq_rows if r.get("near"))
        approx_bad = sum(1 for r in tq_rows if not r["ok"] and not r.get("near"))
        ok_open, why = _opens(rest, "zip" if plan.get("h") == "zip" else fmt)
        info["checks"] += [
            {"ok": cmp["exact_bad"] == 0, "label": f"{cmp['exact_ok']} exact part(s) identical, bit for bit"
             if cmp["exact_bad"] == 0 else f"{cmp['exact_bad']} exact part(s) differ"},
            {"ok": ok_open, "label": f"Opens as {_opens_name(fmt, e['path']) if fmt != 'generic' else 'the same bytes'}: {why}"},
        ]
        if cmp["approx"]:
            info["checks"].append(_target_check(cmp["approx"], approx_near, approx_bad))
        info["max_err"] = max((r["err"] for r in cmp["rows"] if r["how"] == "turboquant"), default=None)
        rows = sorted(cmp["rows"], key=lambda r: -r["size"])
        info["rows"] = sorted(rows[:PARTS_PER_FILE], key=lambda r: r["offset"])
        info["rows_total"] = len(cmp["rows"])
        for k in ("exact_ok", "exact_bad", "approx", "exact_bytes", "approx_bytes"):
            tot[k] += cmp[k]
        tot["approx_bad"] += approx_bad
        tot["approx_near"] += approx_near
        tot["opens_bad"] += not ok_open
        tot["size_bad"] += size_bad
        tot["worst_ratio"] = max(tot["worst_ratio"], cmp["worst_ratio"])
        files.append(info)
    job.progress = 1.0
    all_ok = tot["exact_bad"] == 0 and tot["opens_bad"] == 0 and tot["size_bad"] == 0
    max_err = max((f["max_err"] for f in files if f["max_err"] is not None), default=None)
    return {"kind": "check", "files": files, "totals": tot, "ok": all_ok,
            "warn": tot["approx_bad"] + tot["approx_near"] > 0, "original_size": sum(e["size"] for e in entries),
            "max_err": max_err, "item_kind": it.kind,
            "restored_name": os.path.basename(restored.rstrip(os.sep))}


# ════════════════════════════════════════════════════════════════════════════
#  HTTP
# ════════════════════════════════════════════════════════════════════════════

class Handler(http.server.BaseHTTPRequestHandler):
    app: App = None          # set by make_server()
    server_version = "optima/" + __version__
    protocol_version = "HTTP/1.1"
    timeout = 120            # seconds a connection may stall (e.g. a stuck upload)

    def log_message(self, fmt, *args):  # quiet
        pass

    # helpers ────────────────────────────────────────────────────────────
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj):
        try:
            body = json.dumps(obj, allow_nan=False)
        except ValueError:                      # e.g. an f16 restore that overflowed to inf
            body = json.dumps(_finite(obj), allow_nan=False)
        self._send(code, body.encode(), "application/json; charset=utf-8")

    def _err(self, code: int, msg: str):
        self._json(code, {"error": msg})

    def _host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        port = self.server.server_address[1]
        return origin is None or origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

    def _token_ok(self, query: dict) -> bool:
        tok = self.headers.get("X-TQ-Token") or (query.get("t", [""])[0] if self.command in ("GET", "HEAD") else "")
        return secrets.compare_digest(tok.encode("utf-8", "surrogateescape"), self.app.token.encode())

    def _read_body(self):
        """Read the whole (small) request body up front, so nothing is left on a
        keep-alive connection to be mistaken for the next request."""
        n = int(self.headers.get("Content-Length") or 0)
        if n > (1 << 20):
            self.close_connection = True
            raise ValueError("request too large")
        self._body = self.rfile.read(n) if n else b""

    def _body_json(self) -> dict:
        body = json.loads(self._body or b"{}")
        if not isinstance(body, dict):
            raise ValueError("expected a JSON object")
        return body

    def _item(self, iid: str) -> Item:
        it = self.app.items.get(iid)
        if it is None:
            raise KeyError("no such item")
        return it

    # routing ────────────────────────────────────────────────────────────
    def do_GET(self):
        self._route("GET")

    def do_HEAD(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def do_PUT(self):
        self._route("PUT")

    def do_DELETE(self):
        self._route("DELETE")

    def _route(self, method: str):
        self._body = b""
        self._keep = self.close_connection
        if method == "PUT":
            self.close_connection = True   # restored below once the upload is fully read
        try:
            if method in ("POST", "DELETE"):
                self._read_body()
            if not self._host_ok():
                return self._err(421, "bad host")
            url = urllib.parse.urlsplit(self.path)
            q = urllib.parse.parse_qs(url.query)
            parts = [urllib.parse.unquote(p) for p in url.path.split("/") if p]
            if method == "GET" and not parts:
                if not self._token_ok(q):       # the page embeds the key: only for holders of the link
                    return self._send(403, LOCKED_PAGE.encode(), "text/html; charset=utf-8")
                return self._page()
            if not parts or parts[0] != "api":
                return self._err(404, "not found")
            if not self._token_ok(q):
                return self._err(403, "missing or wrong session token")
            if method != "GET" and not self._origin_ok():
                return self._err(403, "cross-origin request refused")
            return self._api(method, parts[1:], q)
        except KeyError as e:
            self._err(404, str(e).strip("'"))
        except (ValueError, json.JSONDecodeError) as e:
            self._err(400, str(e))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as e:  # pragma: no cover
            traceback.print_exc()
            self._err(500, f"{type(e).__name__}: {e}")

    def _page(self):
        nonce = secrets.token_urlsafe(16)
        html = self.app.page.replace("__TOKEN__", self.app.token).replace("__NONCE__", nonce) \
                   .replace("__VERSION__", __version__)
        csp = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; "
               "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
               "frame-ancestors 'none'")
        self._send(200, html.encode(), "text/html; charset=utf-8",
                   {"Content-Security-Policy": csp, "X-Frame-Options": "DENY"})

    def _api(self, method: str, p: list, q: dict):
        app = self.app
        if p == ["items"] and method == "GET":
            return self._json(200, {"items": [i.public() for i in sorted(app.items.values(), key=lambda i: -i.created)],
                                    "workdir": app.workdir})
        if p == ["items"] and method == "POST":
            body = self._body_json()
            if "path" in body:
                it = app.open_path(str(body["path"]))
                job = app.start(it, "inspect", {})
                return self._json(200, {"item": it.public(), "job": job.public()})
            kind = body.get("kind", "file")
            if kind not in ("file", "dir"):
                raise ValueError("kind must be file or dir")
            it = app.new_upload(str(body.get("name", "upload")), kind)
            return self._json(200, {"item": it.public()})
        if len(p) >= 2 and p[0] == "items":
            it = self._item(p[1])
            rest = p[2:]
            if rest == [] and method == "DELETE":
                if it.busy:
                    raise ValueError("wait for the current task to finish")
                app.remove(it)
                return self._json(200, {"ok": True})
            if rest == [] and method == "GET":
                return self._json(200, {"item": it.public(), "inspect": it.inspect, "check": it.check})
            if rest == ["files"] and method == "PUT":
                if self.headers.get("Content-Length") is None:
                    return self._err(411, "Content-Length required")
                n = int(self.headers["Content-Length"])
                app.put_file(it, q.get("path", [""])[0], self.rfile, n, _mtime_param(q))
                self.close_connection = self._keep  # body fully consumed
                return self._json(200, {"ok": True})
            if rest == ["ready"] and method == "POST":
                app.finish_upload(it)
                job = app.start(it, "inspect", {})
                return self._json(200, {"item": it.public(), "job": job.public()})
            if rest == ["inspect"] and method == "POST":
                job = app.start(it, "inspect", {})
                return self._json(200, {"job": job.public()})
            if rest == ["check"] and method == "POST":
                if it.is_archive:
                    raise ValueError("this is already an Optima archive; unpack it instead")
                job = app.start(it, "check", App.check_settings(self._body_json()))
                return self._json(200, {"job": job.public()})
            if rest == ["unpack"] and method == "POST":
                if not it.is_archive:
                    raise ValueError("not an Optima archive")
                job = app.start(it, "unpack", {})
                return self._json(200, {"job": job.public()})
            if rest == ["save"] and method == "POST":
                return self._json(200, self._save(it, self._body_json()))
            if len(rest) == 2 and rest[0] == "download" and method == "GET":
                return self._download(it, rest[1])
        if len(p) == 2 and p[0] == "jobs" and method == "GET":
            job = app.jobs.get(p[1])
            if job is None:
                raise KeyError("no such job")
            return self._json(200, job.public())
        return self._err(404, "not found")

    def _save(self, it: Item, body: dict) -> dict:
        what = body.get("what", "archive")
        if what not in ("archive", "restored"):
            raise ValueError("what must be archive or restored")
        if "path" in body:
            raise ValueError("saving to a chosen path isn't supported; use the download link")
        if it.busy:
            raise ValueError("wait for the current task to finish")
        src = it.archive if what == "archive" else it.restored
        if not src or not os.path.exists(src):
            raise ValueError("nothing to save yet; run a check first")
        if it.source != "path":
            raise ValueError("this was uploaded, so there is no folder to save next to; use the download link")
        base = it.path.rstrip(os.sep)
        if what == "archive":
            dest = base + ".tqz"
        elif it.is_archive:                     # unpacked archive: its own name, next to the archive
            dest = os.path.join(os.path.dirname(base), os.path.basename(src.rstrip(os.sep)))
        else:
            dest = base + ".restored" + (os.path.splitext(base)[1] if it.kind == "file" else "")
        if os.path.abspath(dest) == os.path.abspath(it.path):
            raise ValueError("that would overwrite the original")
        if os.path.exists(dest) and not body.get("overwrite"):
            return {"ok": False, "exists": True, "path": dest}
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        if os.path.isdir(src):
            if os.path.exists(dest):
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
        else:
            shutil.copyfile(src, dest)
        return {"ok": True, "path": dest}

    def _download(self, it: Item, what: str):
        if it.busy:                             # files are being rewritten
            raise ValueError("wait for the current task to finish")
        if what == "archive":
            src, name = it.archive, (os.path.basename(it.archive) if it.archive else "")
        elif what == "restored":
            src = it.restored
            name = os.path.basename(src.rstrip(os.sep)) if src else ""
        else:
            raise KeyError("unknown download")
        if not src or not os.path.exists(src):
            raise ValueError("nothing to download yet")
        if os.path.isdir(src):
            return self._stream_zip(src, name + ".zip")
        size = os.path.getsize(src)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", _disposition(name))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(src, "rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def _stream_zip(self, folder: str, name: str):
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", _disposition(name))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command == "HEAD":
            return

        class _W:                       # unseekable writer -> zip uses data descriptors
            def __init__(s, f):
                s.f, s.n = f, 0

            def write(s, b):
                s.f.write(b)
                s.n += len(b)
                return len(b)

            def tell(s):
                return s.n

            def flush(s):
                s.f.flush()
        with zipfile.ZipFile(_W(self.wfile), "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for r, ds, fs in os.walk(folder):
                ds.sort()
                for f in sorted(fs):
                    p = os.path.join(r, f)
                    z.write(p, os.path.relpath(p, folder))


def _finite(o):
    """Replace NaN/Infinity (not valid JSON) with None, recursively."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _mtime_param(q: dict) -> float | None:
    """File.lastModified (ms since 1970) sent with an upload, if sane."""
    try:
        ms = float(q.get("mtime", [""])[0])
    except ValueError:
        return None
    return ms / 1000 if math.isfinite(ms) and 0 <= ms < 4e12 else None


LOCKED_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Optima</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<body style="font:15px/1.5 system-ui,sans-serif;margin:48px auto;max-width:560px;padding:0 20px">
<h1 style="font-size:20px">Open Optima from its link</h1>
<p>This page only opens from the link Optima printed when it started; the link ends in
<code>?t=</code> followed by this session's key. Copy it from the terminal, or start Optima again.</p>
</body></html>"""


def _disposition(name: str) -> str:
    ascii_name = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in name) or "download"
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{urllib.parse.quote(name)}"


def make_server(port: int = 0, threads: int = 0, workdir: str | None = None):
    """Create (but don't start) the server. Returns (httpd, app)."""
    app = App(workdir or tempfile.mkdtemp(prefix="optima-"), threads)
    app.page = PAGE_HTML

    class _Handler(Handler):          # one handler class per server, bound to its app
        pass
    _Handler.app = app
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    httpd.daemon_threads = True
    return httpd, app


def _open_privately(url: str, folder: str) -> None:
    """Open `url` in the browser without putting it on a command line, where
    other users of this computer could read it (`ps`): the browser is pointed
    at a private file that redirects to the link."""
    path = os.path.join(folder, "open-optima.html")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        u = json.dumps(url)
        f.write(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={url}">'
                f'<title>Opening Optima</title><script>location.replace({u})</script>'
                f'<p><a href="{url}">Open Optima</a></p>')
    webbrowser.open("file://" + urllib.parse.quote(path.replace(os.sep, "/")))


def serve(port: int = 0, open_browser: bool = True, threads: int = 0, workdir: str | None = None):
    """Run the interface until Ctrl+C. Test archives and restored copies go to a
    new folder inside `workdir` (default: the system temp folder), removed on exit."""
    if workdir:
        os.makedirs(workdir, exist_ok=True)
    session_dir = tempfile.mkdtemp(prefix="optima-", dir=workdir)
    httpd, app = make_server(port, threads, os.path.join(session_dir, "work"))
    os.makedirs(app.workdir, exist_ok=True)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/?t={app.token}"
    free = shutil.disk_usage(session_dir).free
    print(f"Optima is running. Open this link (it holds this session's key):\n\n    {url}\n\n"
          f"Test archives and restored copies go to {app.workdir}\n"
          f"({_human(free)} free there; use --workdir to pick a bigger disk). Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.3, _open_privately, (url, session_dir)).start()

    def _stop(*_):                      # `kill` cleans up like Ctrl+C does
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _stop)
    except ValueError:                  # not the main thread (e.g. embedded in a test)
        pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        shutil.rmtree(session_dir, ignore_errors=True)
    return app


# ############################################################################
#  Part 4 of 4: The interface page (HTML, CSS and JS)
# ############################################################################

# Served at /?t=<session key>. __TOKEN__, __NONCE__ and __VERSION__ are filled in per request.
PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Optima</title>
<style>
/* ── Tokens ─────────────────────────────────────────────────────────────── */
:root {
  color-scheme: light;
  --page: #f4f4f2; --surface-1: #ffffff; --surface-2: #f7f7f5; --surface-3: #ecece8;
  --ink: #191919; --ink-2: #5c5c5c; --line: #e3e3df; --line-control: #8d8d88;
  --primary: #191919; --on-primary: #ffffff; --primary-hover: #3a3a3a;
  --focus: #257de0;
  --ok: #0aac23; --ok-ink: #006c10; --ok-wash: #e9f6eb;
  --warn: #fbb315; --warn-ink: #7a5300; --warn-wash: #fdf4dc;
  --bad: #dc3c3d; --bad-ink: #b42318; --bad-wash: #fdecec;
  --c-f32: #257de0; --c-f16: #f47230; --c-bf16: #00b894; --c-pcm16: #f2a600;
  --c-text: #ee7fac; --c-binary: #008a17; --c-compressed: #6a4ce2;
  --on-data: #ffffff; --on-data-light: #0b0b0b;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  --font-mono: ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  --text-xs: 12px; --text-sm: 13px; --text-md: 14px; --text-lg: 16px; --text-xl: 20px; --text-2xl: 28px; --text-hero: 40px;
  --space-1: 4px; --space-2: 8px; --space-3: 12px; --space-4: 16px; --space-5: 24px; --space-6: 32px; --space-7: 48px;
  --radius-sm: 4px; --radius-md: 8px; --radius-lg: 12px;
  --shadow-1: 0 1px 2px rgba(11, 11, 11, .05);
  --dur-fast: 120ms; --dur: 200ms; --ease: cubic-bezier(.2, .7, .2, 1);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0e0e0f; --surface-1: #191919; --surface-2: #202021; --surface-3: #2a2a2c;
    --ink: #efefef; --ink-2: #a3a3a3; --line: #2e2e30; --line-control: #6e6e72;
    --primary: #efefef; --on-primary: #191919; --primary-hover: #d0d0d0;
    --focus: #5aa2f0;
    --ok-ink: #53c556; --ok-wash: #13261a; --warn-ink: #fbb315; --warn-wash: #2b2210;
    --bad-ink: #ff7b7b; --bad-wash: #2e1515;
    --c-f32: #338ced; --c-f16: #e76624; --c-bf16: #00a888; --c-pcm16: #d28e05;
    --c-text: #e24d8b; --c-binary: #0aac23; --c-compressed: #9887ef;
    --shadow-1: none;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0e0e0f; --surface-1: #191919; --surface-2: #202021; --surface-3: #2a2a2c;
  --ink: #efefef; --ink-2: #a3a3a3; --line: #2e2e30; --line-control: #6e6e72;
  --primary: #efefef; --on-primary: #191919; --primary-hover: #d0d0d0;
  --focus: #5aa2f0;
  --ok-ink: #53c556; --ok-wash: #13261a; --warn-ink: #fbb315; --warn-wash: #2b2210;
  --bad-ink: #ff7b7b; --bad-wash: #2e1515;
  --c-f32: #338ced; --c-f16: #e76624; --c-bf16: #00a888; --c-pcm16: #d28e05;
  --c-text: #e24d8b; --c-binary: #0aac23; --c-compressed: #9887ef;
  --shadow-1: none;
}

/* ── Base ───────────────────────────────────────────────────────────────── */
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--page); color: var(--ink); }
body { font: 400 var(--text-md)/20px var(--font-sans); -webkit-font-smoothing: antialiased; }
h1, h2, h3, p { margin: 0; }
button, input, select { font: inherit; color: inherit; }
a { color: inherit; }
.mono { font-family: var(--font-mono); font-size: var(--text-sm); font-variant-numeric: tabular-nums; }
.muted { color: var(--ink-2); }
.small { font-size: var(--text-xs); line-height: 16px; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; border-radius: var(--radius-sm); }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { transition: none !important; animation: none !important; } }

/* ── Frame ──────────────────────────────────────────────────────────────── */
.topbar { position: sticky; top: 0; z-index: 5; display: flex; align-items: center; gap: var(--space-5);
  height: 56px; padding: 0 var(--space-5); background: var(--surface-1); border-bottom: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: var(--space-2); font-weight: 650; font-size: var(--text-lg); letter-spacing: -.01em; }
.brand svg { display: block; }
.brand .ver { font: 400 var(--text-xs)/16px var(--font-mono); color: var(--ink-2); }
.steps { flex: 1; display: flex; justify-content: center; }
.steps ol { display: flex; gap: var(--space-2); list-style: none; margin: 0; padding: 0; }
.steps li { display: flex; align-items: center; gap: var(--space-2); font-size: var(--text-sm); color: var(--ink-2); }
.steps li + li::before { content: ""; width: 24px; height: 1px; background: var(--line-control); margin-right: var(--space-1); }
.steps .dot { width: 20px; height: 20px; border-radius: 50%; border: 1px solid var(--line-control); display: grid; place-items: center;
  font: 600 11px/1 var(--font-sans); color: var(--ink-2); background: var(--surface-1); }
.steps li[data-state="current"] { color: var(--ink); font-weight: 600; }
.steps li[data-state="current"] .dot { border-color: var(--ink); color: var(--ink); }
.steps li[data-state="done"] { color: var(--ink); }
.steps li[data-state="done"] .dot { background: var(--primary); border-color: var(--primary); color: var(--on-primary); }
.layout { display: grid; grid-template-columns: 300px minmax(0, 1fr); gap: var(--space-5); max-width: 1280px; margin: 0 auto; padding: var(--space-5); }
.rail { display: flex; flex-direction: column; gap: var(--space-4); position: sticky; top: 80px; align-self: start; }
main { display: flex; flex-direction: column; gap: var(--space-4); min-width: 0; }


/* ── Surfaces ───────────────────────────────────────────────────────────── */
.card { background: var(--surface-1); border: 1px solid var(--line); border-radius: var(--radius-lg); box-shadow: var(--shadow-1); padding: var(--space-5); }
.card.tight { padding: var(--space-4); }
.card-head { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-3); margin-bottom: var(--space-4); }
.card-title { font-size: var(--text-lg); line-height: 24px; font-weight: 600; }
.eyebrow { font-size: var(--text-xs); line-height: 16px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: var(--ink-2); }
.divider { height: 1px; background: var(--line); margin: var(--space-4) 0; border: 0; }

/* ── Buttons ────────────────────────────────────────────────────────────── */
.btn { display: inline-flex; align-items: center; justify-content: center; gap: var(--space-2); height: 36px; padding: 0 var(--space-4);
  border-radius: var(--radius-md); border: 1px solid transparent; font-weight: 600; font-size: var(--text-md); cursor: pointer;
  text-decoration: none; white-space: nowrap; transition: background var(--dur-fast) var(--ease), border-color var(--dur-fast) var(--ease); }
.btn svg { flex: none; }
.btn.primary { background: var(--primary); color: var(--on-primary); }
.btn.primary:hover { background: var(--primary-hover); }
.btn.secondary { background: var(--surface-1); border-color: var(--line-control); }
.btn.secondary:hover { background: var(--surface-2); }
.btn.ghost { background: transparent; color: var(--ink-2); }
.btn.ghost:hover { background: var(--surface-2); color: var(--ink); }
.btn.sm { height: 28px; padding: 0 var(--space-3); font-size: var(--text-sm); }
.btn.block { width: 100%; }
.btn[disabled], .btn[aria-disabled="true"] { opacity: .45; cursor: not-allowed; pointer-events: none; }

/* ── Inputs ─────────────────────────────────────────────────────────────── */
.field { display: flex; flex-direction: column; gap: var(--space-1); }
.label { font-size: var(--text-sm); font-weight: 600; }
.input { height: 36px; padding: 0 var(--space-3); border: 1px solid var(--line-control); border-radius: var(--radius-md);
  background: var(--surface-1); min-width: 0; }
.input::placeholder { color: var(--ink-2); }
.input-row { display: flex; gap: var(--space-2); }
.input-row .input { flex: 1; }
.seg { display: flex; padding: 2px; gap: 2px; border: 1px solid var(--line-control); border-radius: var(--radius-md); background: var(--surface-2); }
.seg label { flex: 1; position: relative; }
.seg input { position: absolute; opacity: 0; inset: 0; margin: 0; cursor: pointer; }
.seg span { display: block; text-align: center; padding: 6px var(--space-2); border-radius: 6px; font-size: var(--text-sm); font-weight: 600; color: var(--ink-2); cursor: pointer; }
.seg input:checked + span { background: var(--surface-1); color: var(--ink); box-shadow: 0 0 0 1px var(--line-control); }
.seg input:focus-visible + span { outline: 2px solid var(--focus); outline-offset: 1px; }
.seg input:disabled + span { opacity: .45; cursor: not-allowed; }
.slider { display: flex; align-items: center; gap: var(--space-3); }
.slider input[type=range] { flex: 1; accent-color: var(--primary); height: 24px; }
.slider output { min-width: 52px; text-align: right; }
.hint { font-size: var(--text-xs); line-height: 16px; color: var(--ink-2); }

/* ── Badges ─────────────────────────────────────────────────────────────── */
.badge { display: inline-flex; align-items: center; gap: var(--space-1); height: 22px; padding: 0 var(--space-2); border-radius: var(--radius-sm);
  font-size: var(--text-xs); font-weight: 600; border: 1px solid var(--line-control); color: var(--ink); background: var(--surface-1); white-space: nowrap; }
.badge.ok { border-color: transparent; background: var(--ok-wash); color: var(--ok-ink); }
.badge.warn { border-color: transparent; background: var(--warn-wash); color: var(--warn-ink); }
.badge.bad { border-color: transparent; background: var(--bad-wash); color: var(--bad-ink); }
.badge.solid { background: var(--primary); color: var(--on-primary); border-color: var(--primary); }
.badge.quiet { color: var(--ink-2); border-color: var(--line); }

/* ── Dropzone ───────────────────────────────────────────────────────────── */
.dropzone { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--space-4); text-align: center;
  min-height: 340px; padding: var(--space-7) var(--space-5); border: 1.5px dashed var(--line-control); border-radius: var(--radius-lg); background: var(--surface-1); }
.dropzone.over, body.dragging .dropzone { border-color: var(--focus); background: var(--surface-2); }
.dropzone h1 { font-size: var(--text-2xl); line-height: 34px; font-weight: 650; letter-spacing: -.015em; }
.dropzone p { max-width: 520px; color: var(--ink-2); }
.dropzone .row { display: flex; gap: var(--space-2); flex-wrap: wrap; justify-content: center; }
.how { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-4); margin-top: var(--space-2); max-width: 720px; text-align: left; }
.how div { border-top: 1px solid var(--line); padding-top: var(--space-3); }
.how b { display: block; font-size: var(--text-sm); margin-bottom: 2px; }
.how span { font-size: var(--text-sm); color: var(--ink-2); }
.drop-veil { position: fixed; inset: 0; z-index: 20; display: none; place-items: center; background: color-mix(in srgb, var(--page) 80%, transparent);
  border: 3px dashed var(--focus); font-size: var(--text-xl); font-weight: 600; pointer-events: none; }
body.dragging .drop-veil { display: grid; }

/* ── Rail lists ─────────────────────────────────────────────────────────── */
.items { display: flex; flex-direction: column; gap: 2px; margin: 0; padding: 0; list-style: none; }
.items button { width: 100%; display: flex; align-items: center; gap: var(--space-2); padding: var(--space-2); border: 0; border-radius: var(--radius-md);
  background: transparent; text-align: left; cursor: pointer; }
.items button:hover { background: var(--surface-2); }
.items button[aria-current="true"] { background: var(--surface-3); }
.items .nm { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; font-size: var(--text-sm); }
.items .st { font-size: var(--text-xs); color: var(--ink-2); white-space: nowrap; }
.empty-note { font-size: var(--text-sm); color: var(--ink-2); }

/* ── File header ────────────────────────────────────────────────────────── */
.filehead { display: flex; gap: var(--space-4); align-items: center; }
.filehead .glyph { width: 48px; height: 48px; flex: none; border-radius: var(--radius-md); background: var(--surface-3); display: grid; place-items: center; color: var(--ink-2); }
.filehead h1 { font-size: var(--text-xl); line-height: 28px; font-weight: 650; overflow-wrap: anywhere; }
.filehead .meta { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); margin-top: var(--space-1); color: var(--ink-2); font-size: var(--text-sm); }
.filehead .grow { flex: 1; min-width: 0; }

/* ── Key-value grid ─────────────────────────────────────────────────────── */
.kv { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: var(--space-4) var(--space-5); }
.kv dt { font-size: var(--text-xs); line-height: 16px; color: var(--ink-2); }
.kv dd { margin: 2px 0 0; font-weight: 600; overflow-wrap: anywhere; }

/* ── Segment map (tall segmented bar) ───────────────────────────────────── */
.segbar { display: flex; gap: 2px; height: 28px; width: 100%; margin: var(--space-3) 0 var(--space-2); }
.segbar.dense { gap: 0; }
.segbar .blk { height: 100%; min-width: 1px; border-radius: var(--radius-sm); position: relative; overflow: hidden; outline: none; }
.segbar.dense .blk { border-radius: 0; }
.segbar.dense .blk:first-child { border-radius: var(--radius-sm) 0 0 var(--radius-sm); }
.segbar.dense .blk:last-child { border-radius: 0 var(--radius-sm) var(--radius-sm) 0; }
.segbar .blk span { position: absolute; left: 6px; top: 50%; transform: translateY(-50%); font-size: var(--text-xs); font-weight: 600; white-space: nowrap; color: var(--on-data); pointer-events: none; }
.segbar .blk.light span { color: var(--on-data-light); }
.segbar .blk:hover, .segbar .blk:focus-visible { filter: brightness(1.08); box-shadow: inset 0 0 0 2px var(--surface-1); }
.c-f32 { background: var(--c-f32); } .c-f16 { background: var(--c-f16); } .c-bf16 { background: var(--c-bf16); }
.c-pcm16 { background: var(--c-pcm16); } .c-text { background: var(--c-text); } .c-binary { background: var(--c-binary); }
.c-compressed { background: var(--c-compressed); }
.axis { display: flex; justify-content: space-between; font: 400 var(--text-xs)/16px var(--font-mono); color: var(--ink-2); }
.legend { display: flex; flex-wrap: wrap; gap: var(--space-2) var(--space-4); margin-top: var(--space-3); list-style: none; padding: 0; }
.legend li { display: flex; align-items: center; gap: var(--space-2); font-size: var(--text-sm); }
.legend i { width: 10px; height: 10px; border-radius: 2px; flex: none; }
.legend .v { color: var(--ink-2); font-variant-numeric: tabular-nums; }

/* ── Stat tiles ─────────────────────────────────────────────────────────── */
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(132px, 1fr)); gap: var(--space-3); }
.stat { border: 1px solid var(--line); border-radius: var(--radius-md); padding: var(--space-3) var(--space-4); background: var(--surface-2); }
.stat .lbl { font-size: var(--text-xs); line-height: 16px; color: var(--ink-2); }
.stat .val { font-size: var(--text-xl); line-height: 28px; font-weight: 650; margin-top: 2px; letter-spacing: -.01em; }
.stat .sub { font-size: var(--text-xs); line-height: 16px; color: var(--ink-2); margin-top: 2px; }
.stat.hero .val { font-size: var(--text-hero); line-height: 44px; }

/* ── Check list ─────────────────────────────────────────────────────────── */
.checks { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: var(--space-2); }
.checks li { display: flex; gap: var(--space-2); align-items: flex-start; font-size: var(--text-md); }
.checks svg { flex: none; margin-top: 2px; }
.ic-ok { color: var(--ok-ink); } .ic-warn { color: var(--warn-ink); } .ic-bad { color: var(--bad-ink); }
.verdict { display: flex; align-items: center; gap: var(--space-3); flex-wrap: wrap; padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); font-weight: 600; }
.verdict.ok { background: var(--ok-wash); color: var(--ok-ink); }
.verdict.warn { background: var(--warn-wash); color: var(--warn-ink); }
.verdict.bad { background: var(--bad-wash); color: var(--bad-ink); }
.verdict .muted { font-weight: 400; color: inherit; opacity: .85; }

/* ── Tables ─────────────────────────────────────────────────────────────── */
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: var(--radius-md); }
table { width: 100%; min-width: 560px; border-collapse: collapse; font-size: var(--text-sm); }
th { text-align: left; font-weight: 600; font-size: var(--text-xs); color: var(--ink-2); background: var(--surface-2); padding: var(--space-2) var(--space-3); border-bottom: 1px solid var(--line); white-space: nowrap; position: sticky; top: 0; }
td { padding: var(--space-2) var(--space-3); border-bottom: 1px solid var(--line); vertical-align: top; }
tr:last-child td { border-bottom: 0; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.name { max-width: 360px; overflow-wrap: anywhere; }
tr.expandable { cursor: pointer; }
tr.expandable:hover td { background: var(--surface-2); }
tr.sub td { background: var(--surface-2); padding: var(--space-3); }
.scroll { max-height: 440px; overflow: auto; }
.swatch { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 6px; vertical-align: 1px; }

/* ── Progress ───────────────────────────────────────────────────────────── */
.progress { display: flex; flex-direction: column; gap: var(--space-2); }
.bar { height: 6px; border-radius: 3px; background: var(--surface-3); overflow: hidden; position: relative; }
.bar i { position: absolute; inset: 0 auto 0 0; background: var(--primary); border-radius: 3px; transition: width var(--dur) var(--ease); }
.bar.indet i { width: 30%; animation: indet 1.2s var(--ease) infinite; }
@keyframes indet { from { left: -30%; } to { left: 100%; } }
.progress .line { display: flex; justify-content: space-between; gap: var(--space-3); font-size: var(--text-sm); }

/* ── Alerts, toast, tooltip ─────────────────────────────────────────────── */
.alert { display: flex; gap: var(--space-3); align-items: flex-start; padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); font-size: var(--text-md); }
.alert.bad { background: var(--bad-wash); color: var(--bad-ink); }
.alert.warn { background: var(--warn-wash); color: var(--warn-ink); }
.alert.info { background: var(--surface-2); color: var(--ink); border: 1px solid var(--line); }
.alert .grow { flex: 1; }
.toast { position: fixed; right: var(--space-5); bottom: var(--space-5); z-index: 30; display: flex; flex-direction: column; gap: var(--space-2); }
.toast div { background: var(--primary); color: var(--on-primary); padding: var(--space-3) var(--space-4); border-radius: var(--radius-md); font-size: var(--text-sm); max-width: 420px; box-shadow: 0 6px 24px rgba(0,0,0,.18); }
.toast div.bad { background: var(--bad-ink); color: #fff; }
.tip { position: fixed; z-index: 40; pointer-events: none; background: var(--primary); color: var(--on-primary); padding: var(--space-2) var(--space-3);
  border-radius: var(--radius-md); font-size: var(--text-xs); line-height: 16px; max-width: 320px; box-shadow: 0 6px 24px rgba(0,0,0,.18); }
.tip b { display: block; font-size: var(--text-sm); }
.actions { display: flex; flex-wrap: wrap; gap: var(--space-2); align-items: center; }
.stack { display: flex; flex-direction: column; gap: var(--space-4); }
.row { display: flex; gap: var(--space-3); align-items: center; flex-wrap: wrap; }
.spacer { flex: 1; }
.settings { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: var(--space-4); align-items: start; }
details summary { cursor: pointer; font-size: var(--text-sm); font-weight: 600; color: var(--ink-2); }
details summary:hover { color: var(--ink); }

/* ── Narrow screens (last, so they win) ────────────────────────────── */
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; padding: var(--space-4); }
  .rail { position: static; order: 2; }
  .steps { display: none; }
  .items { max-height: 220px; overflow: auto; }
  .filehead { flex-wrap: wrap; }
  .filehead .glyph { display: none; }
  .card { padding: var(--space-4); }
}
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><rect x="0.5" y="0.5" width="21" height="21" rx="5" fill="none" stroke="currentColor"/><rect x="5" y="12" width="2.5" height="5" rx="1" fill="currentColor"/><rect x="9.75" y="8" width="2.5" height="9" rx="1" fill="currentColor"/><rect x="14.5" y="5" width="2.5" height="12" rx="1" fill="currentColor"/></svg>
    <span>Optima</span><span class="ver">v__VERSION__</span>
  </div>
  <nav class="steps" aria-label="Progress"><ol id="steps"></ol></nav>
  <button class="btn ghost sm" id="theme" type="button" aria-label="Colour theme">Theme: system</button>
</header>
<div class="layout">
  <aside class="rail" aria-label="Import and recent files">
    <section class="card tight stack">
      <div class="eyebrow">Import</div>
      <div class="actions">
        <button class="btn secondary sm" type="button" id="pick-file">Choose file</button>
        <button class="btn secondary sm" type="button" id="pick-folder">Choose folder</button>
      </div>
      <form id="path-form" class="field" autocomplete="off">
        <label class="label" for="path">Or open a path on this computer</label>
        <div class="input-row">
          <input class="input mono" id="path" name="path" placeholder="/games/MyGame or C:\models\x.gguf" spellcheck="false">
          <button class="btn secondary sm" type="submit" style="height:36px">Open</button>
        </div>
        <span class="hint">Opening a path reads the file in place, which is best for very large files.</span>
      </form>
      <input type="file" id="file-input" hidden>
      <input type="file" id="folder-input" webkitdirectory hidden>
    </section>
    <section class="card tight stack">
      <div class="eyebrow">This session</div>
      <ul class="items" id="items"></ul>
    </section>
  </aside>
  <main id="main"></main>
</div>
<div class="drop-veil" aria-hidden="true">Drop to import</div>
<div class="tip" id="tip" role="tooltip" hidden></div>
<div class="toast" id="toast" role="status" aria-live="polite"></div>
<div class="sr-only" id="live" aria-live="polite"></div>

<script nonce="__NONCE__">
(() => {
"use strict";
const TOKEN = "__TOKEN__";
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const CLASS = {
  f32: "float32", f16: "float16", bf16: "bfloat16", pcm16: "16-bit audio",
  text: "text", binary: "other binary", compressed: "already compressed",
};
const LIGHT_FILL = new Set(["pcm16"]);   // near-black label on yellow
const MODES = {
  default: "TurboQuant only AI tensors. Everything else is lossless.",
  aggressive: "Also TurboQuant meshes, audio and float data found inside unknown files.",
  lossless: "Nothing is approximated. Every file restores bit for bit.",
};
const QUALITY_STEPS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1];

/* ── Formatting ───────────────────────────────────────────────────────── */
function fmtBytes(n) {
  if (n == null) return "—";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  if (i === 0) return `${n.toLocaleString()} B`;
  return `${v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)} ${u[i]}`;
}
const fmtPct = x => x == null ? "—" : `${(x * 100).toFixed(x * 100 >= 10 ? 1 : 2)}%`;
const fmtQ = q => `${+(q * 100).toFixed(1)}%`;
const fmtSecs = s => s < 1 ? `${Math.round(s * 1000)} ms` : s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
const fmtNum = n => Number(n).toLocaleString();
const ratio = (a, b) => b ? `${(a / b).toFixed(a / b >= 10 ? 1 : 2)}×` : "—";

/* ── Icons ────────────────────────────────────────────────────────────── */
const ICONS = {
  ok: '<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>',
  warn: '<path d="M8 2.5l6 11H2z" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M8 6.5v3.2M8 11.6v.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>',
  bad: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M5.8 5.8l4.4 4.4M10.2 5.8l-4.4 4.4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>',
  file: '<path d="M4 1.5h5l3.5 3.5v9.5H4z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/><path d="M9 1.5V5h3.5" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/>',
  folder: '<path d="M1.5 4h5l1.5 1.5h6.5v8h-13z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/>',
  archive: '<rect x="2" y="2.5" width="12" height="11" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M5 9.5h1.5M7.5 7.5H9M10 5.5h1.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>',
  down: '<path d="M8 2v8.5M4.5 7.5L8 11l3.5-3.5M3 14h10" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>',
  save: '<path d="M2.5 2.5h8.5l2.5 2.5v8.5h-11z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/><path d="M5 2.5v3.5h5V2.5M5 13.5V9.5h6v4" fill="none" stroke="currentColor" stroke-width="1.3"/>',
  play: '<path d="M5 3l8 5-8 5z" fill="currentColor"/>',
  x: '<path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>',
};
const icon = (n, s = 16, cls = "") => `<svg class="${cls}" width="${s}" height="${s}" viewBox="0 0 16 16" aria-hidden="true">${ICONS[n]}</svg>`;

/* ── API ──────────────────────────────────────────────────────────────── */
async function api(method, path, body) {
  const r = await fetch("/api" + path, {
    method,
    headers: { "X-TQ-Token": TOKEN, ...(body !== undefined ? { "Content-Type": "application/json" } : {}) },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await r.json(); } catch (_) { /* empty body */ }
  if (!r.ok) throw new Error((data && data.error) || `Request failed (${r.status})`);
  return data;
}
function putFile(id, rel, file, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("PUT", `/api/items/${id}/files?path=${encodeURIComponent(rel)}&mtime=${file.lastModified || ""}`);
    x.setRequestHeader("X-TQ-Token", TOKEN);
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = e => onProgress(e.loaded);
    x.onload = () => {
      if (x.status === 200) return resolve();
      let msg = `Upload failed (${x.status})`;
      try { msg = JSON.parse(x.responseText).error || msg; } catch (_) {}
      reject(new Error(msg));
    };
    x.onerror = () => reject(new Error("Upload failed: the connection to Optima was lost"));
    x.send(file);
  });
}
const dl = (id, what) => `/api/items/${encodeURIComponent(id)}/download/${what}?t=${encodeURIComponent(TOKEN)}`;

/* ── State ────────────────────────────────────────────────────────────── */
const S = { order: [], views: {}, cur: null, settings: { mode: "default", quality: 0.03, level: "normal" } };
const store = {
  get(k, d) { try { const v = localStorage.getItem("optima." + k); return v == null ? d : JSON.parse(v); } catch (_) { return d; } },
  set(k, v) { try { localStorage.setItem("optima." + k, JSON.stringify(v)); } catch (_) {} },
};
Object.assign(S.settings, store.get("settings", {}));
if (!MODES[S.settings.mode]) S.settings.mode = "default";

function view(id) { return S.views[id]; }
function addView(item) {
  if (!S.views[item.id]) { S.views[item.id] = { item, inspect: null, check: null, job: null, upload: null, error: null, open: {}, saved: false }; S.order.unshift(item.id); }
  else S.views[item.id].item = item;
  return S.views[item.id];
}

/* ── Toast & tooltip ─────────────────────────────────────────────────── */
function toast(msg, bad = false) {
  const d = document.createElement("div");
  if (bad) d.className = "bad";
  d.textContent = msg;
  $("#toast").appendChild(d);
  setTimeout(() => d.remove(), bad ? 7000 : 4000);
}
const tip = $("#tip");
function showTip(html, x, y) {
  tip.innerHTML = html; tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(window.innerWidth - w - 8, x + 12) + "px";
  tip.style.top = (y - h - 12 < 8 ? y + 16 : y - h - 12) + "px";
}
const hideTip = () => { tip.hidden = true; };

/* ── Import ───────────────────────────────────────────────────────────── */
async function importUpload(name, kind, files) {
  const total = files.reduce((a, f) => a + f.file.size, 0);
  let item;
  try { item = (await api("POST", "/items", { name, kind })).item; }
  catch (e) { return toast(e.message, true); }
  const v = addView(item);
  v.upload = { done: 0, total, count: files.length };
  select(item.id);
  try {
    let base = 0;
    for (const f of files) {
      await putFile(item.id, f.rel, f.file, loaded => { v.upload.done = base + loaded; updateProgress(item.id); });
      base += f.file.size;
      v.upload.done = base;
    }
    const r = await api("POST", `/items/${item.id}/ready`);
    v.upload = null; v.item = r.item;
    watch(item.id, r.job);
  } catch (e) {
    v.upload = null; v.error = e.message; render();
  }
}
async function importPath(path) {
  try {
    const r = await api("POST", "/items", { path });
    addView(r.item);
    select(r.item.id);
    watch(r.item.id, r.job);
  } catch (e) { toast(e.message, true); }
}
async function filesFromDrop(dt) {
  const entries = [...dt.items].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (!entries.length) return [...dt.files].map(f => ({ name: f.name, kind: "file", files: [{ rel: f.name, file: f }] }));
  const out = [];
  for (const en of entries) {
    if (en.isFile) {
      const f = await new Promise((res, rej) => en.file(res, rej));
      out.push({ name: f.name, kind: "file", files: [{ rel: f.name, file: f }] });
    } else {
      const files = [];
      await walk(en, "", files);
      out.push({ name: en.name, kind: "dir", files });
    }
  }
  return out;
}
async function walk(dir, prefix, out) {
  const reader = dir.createReader();
  for (;;) {
    const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
    if (!batch.length) break;
    for (const en of batch) {
      if (en.isFile) out.push({ rel: prefix + en.name, file: await new Promise((res, rej) => en.file(res, rej)) });
      else await walk(en, prefix + en.name + "/", out);
    }
  }
}

/* ── Jobs ─────────────────────────────────────────────────────────────── */
function watch(id, job) {
  const v = view(id);
  v.job = job; v.error = null;
  render();
  let fails = 0;
  const tick = async () => {
    if (!S.views[id]) return;                       // removed meanwhile
    let j;
    try { j = await api("GET", `/jobs/${job.id}`); fails = 0; }
    catch (e) {                                     // a blip: try a few more times before giving up
      if (++fails < 6 && !/no such job/.test(e.message)) return setTimeout(tick, 500 * fails);
      v.job = null; v.error = e.message; return id === S.cur ? render() : renderItems();
    }
    v.job = j;
    if (j.state === "running") { updateProgress(id); return setTimeout(tick, 350); }
    v.job = null;
    if (j.state === "error") v.error = j.error;
    else if (j.kind === "inspect") v.inspect = j.result;
    else { v.check = j.result; v.saved = false; }
    try { v.item = (await api("GET", `/items/${id}`)).item; } catch (_) {}
    announce(`${v.item.name}: ${j.state === "error" ? "failed" : j.kind === "inspect" ? "inspected"
      : j.kind === "unpack" ? "unpacked" : !j.result.ok ? "problems found" : j.result.warn ? "verified, with warnings" : "verified"}`);
    if (id === S.cur) render(); else keepFocus(renderItems);
  };
  setTimeout(tick, 250);
}
function announce(msg) { const el = $("#live"); el.textContent = ""; setTimeout(() => { el.textContent = msg; }, 50); }
async function reinspect() {
  const v = view(S.cur);
  if (!v || v.job) return;
  try { watch(v.item.id, (await api("POST", `/items/${v.item.id}/inspect`)).job); }
  catch (e) { toast(e.message, true); }
}
async function runCheck() {
  const v = view(S.cur);
  if (!v || v.job) return;
  try {
    const path = v.item.is_archive ? "unpack" : "check";
    const r = await api("POST", `/items/${v.item.id}/${path}`, v.item.is_archive ? {} : S.settings);
    v.check = null;
    watch(v.item.id, r.job);
  } catch (e) { toast(e.message, true); }
}
async function save(what, overwrite = false) {
  const v = view(S.cur);
  try {
    const r = await api("POST", `/items/${v.item.id}/save`, { what, overwrite });
    if (r.exists) { v.confirm = { what, path: r.path }; return render(); }
    v.confirm = null; v.saved = true; render();
    toast(`Saved to ${r.path}`);
  } catch (e) { toast(e.message, true); }
}
async function removeItem(id) {
  try { await api("DELETE", `/items/${id}`); } catch (e) { return toast(e.message, true); }
  delete S.views[id];
  S.order = S.order.filter(x => x !== id);
  if (S.cur === id) S.cur = S.order[0] || null;
  render();
}
function select(id) { S.cur = id; render(); window.scrollTo({ top: 0 }); }

/* ── Rendering: frame ─────────────────────────────────────────────────── */
function stepState() {
  const v = S.cur && view(S.cur);
  const done = { import: !!(v && !v.upload), inspect: !!(v && v.inspect), check: !!(v && v.check), save: !!(v && v.saved) };
  const order = ["import", "inspect", "check", "save"];
  const cur = order.find(k => !done[k]) || "save";
  return order.map(k => ({ k, state: done[k] ? "done" : k === cur ? "current" : "todo" }));
}
function renderSteps() {
  const names = { import: "Import", inspect: "Inspect", check: "Check", save: "Save" };
  $("#steps").innerHTML = stepState().map((s, i) =>
    `<li data-state="${s.state}" ${s.state === "current" ? 'aria-current="step"' : ""}><span class="dot">${s.state === "done" ? icon("ok", 12) : i + 1}</span>${names[s.k]}</li>`).join("");
}
function renderItems() {
  const ul = $("#items");
  if (!S.order.length) { ul.innerHTML = `<li class="empty-note">Nothing imported yet.</li>`; return; }
  ul.innerHTML = S.order.map(id => {
    const v = view(id), it = v.item;
    const st = v.upload ? "uploading" : v.job ? (v.job.kind === "inspect" ? "inspecting" : v.job.kind === "unpack" ? "unpacking" : "checking")
      : v.error ? "error" : v.check ? (v.check.kind === "unpack" ? "unpacked" : (v.check.ok ? "verified" : "problems")) : v.inspect ? "inspected" : "";
    const ic = it.is_archive ? "archive" : it.kind === "dir" ? "folder" : "file";
    return `<li><button type="button" data-select="${esc(id)}" aria-current="${S.cur === id}">${icon(ic, 16, "muted")}<span class="nm">${esc(it.name)}</span><span class="st">${st}</span></button></li>`;
  }).join("");
}
/* Re-rendering replaces DOM nodes, so put keyboard focus back on the same
   control afterwards: arrowing through a radio group or toggling a row keeps
   your place. */
function focusKey(el) {
  if (!el || el === document.body || !el.matches) return null;
  const q = CSS.escape;
  if (el.dataset.toggle) return `[data-toggle="${q(el.dataset.toggle)}"]`;
  if (el.dataset.select) return `[data-select="${q(el.dataset.select)}"]`;
  if (el.dataset.act) return `[data-act="${q(el.dataset.act)}"]`;
  if (el.type === "radio" && el.name) return `input[name="${q(el.name)}"][value="${q(el.value)}"]`;
  if (el.id) return "#" + q(el.id);
  return null;
}
function keepFocus(fn) {
  const key = focusKey(document.activeElement);
  fn();
  if (!key) return;
  const el = document.querySelector(key);
  if (el && el !== document.activeElement && !el.disabled) el.focus({ preventScroll: true });
}
function render() {
  keepFocus(() => {
    renderSteps(); renderItems();
    const main = $("#main");
    const v = S.cur && view(S.cur);
    main.innerHTML = v ? viewItem(v) : viewEmpty();
    if (v) afterRender(v);
  });
}

/* ── Rendering: empty state ──────────────────────────────────────────── */
function viewEmpty() {
  return `<section class="dropzone" id="dropzone">
    <svg width="40" height="40" viewBox="0 0 16 16" aria-hidden="true" class="muted">${ICONS.down}</svg>
    <h1>Drop a file or folder to check it</h1>
    <p>AI models, game assets, or anything else. Optima shows what is inside, does a real test pack, and proves the round trip before you save anything.</p>
    <div class="row">
      <button class="btn primary" type="button" data-act="pick-file">Choose file</button>
      <button class="btn secondary" type="button" data-act="pick-folder">Choose folder</button>
    </div>
    <div class="how">
      <div><b>1 · Inspect</b><span>Format, structure and a map of what every part of the file is.</span></div>
      <div><b>2 · Check</b><span>A real pack and unpack, compared part by part against the original.</span></div>
      <div><b>3 · Save</b><span>Keep the .tqz next to the original or download it. A .tqz you drop in can be unpacked here too.</span></div>
    </div>
  </section>`;
}

/* ── Rendering: item ─────────────────────────────────────────────────── */
function viewItem(v) {
  const it = v.item, ins = v.inspect;
  const glyph = it.is_archive ? "archive" : it.kind === "dir" ? "folder" : "file";
  let meta = [];
  if (ins) {
    if (ins.kind === "file") meta = [`<span class="badge">${esc(ins.format_label)}</span>`, `<span>${fmtBytes(ins.size)}</span>`];
    if (ins.kind === "dir") meta = [`<span class="badge">Folder</span>`, `<span>${fmtNum(ins.count)} files · ${fmtBytes(ins.size)}</span>`];
    if (ins.kind === "archive") meta = [`<span class="badge solid">Optima archive</span>`, `<span>${fmtBytes(ins.size)}</span>`];
  }
  meta.push(`<span>${it.source === "path" ? "opened in place" : "uploaded to this session"}</span>`);
  return `
  <section class="card">
    <div class="filehead">
      <div class="glyph">${icon(glyph, 24)}</div>
      <div class="grow"><h1>${esc(it.name)}</h1><div class="meta">${meta.join('<span aria-hidden="true">·</span>')}</div>
        ${it.path ? `<div class="mono muted small" style="margin-top:4px;overflow-wrap:anywhere">${esc(it.path)}</div>` : ""}</div>
      <button class="btn ghost sm" type="button" data-act="remove" ${v.job || v.upload ? "disabled" : ""}>${icon("x", 14)}Remove</button>
    </div>
  </section>
  ${v.error ? `<div class="alert bad" role="alert">${icon("bad", 18)}<div class="grow"><b>Something went wrong.</b> ${esc(v.error)}</div></div>` : ""}
  ${sectionInspect(v)}
  ${ins ? (it.is_archive ? sectionUnpack(v) : sectionCheck(v)) : ""}`;
}
function progressBlock(v) {
  if (v.upload) {
    const p = v.upload.total ? v.upload.done / v.upload.total : 0;
    return progressHTML("Uploading", `${fmtBytes(v.upload.done)} of ${fmtBytes(v.upload.total)}${v.upload.count > 1 ? ` · ${fmtNum(v.upload.count)} files` : ""}`, p, "");
  }
  const j = v.job;
  const right = [j.written != null ? `${fmtBytes(j.written)} written` : "", fmtSecs(j.elapsed)].filter(Boolean).join(" · ");
  return progressHTML(j.stage + "…", right, j.progress, j.detail);
}
function progressHTML(stage, right, p, detail) {
  const det = p == null;
  return `<div class="progress" id="progress">
    <div class="line"><b>${esc(stage)}</b><span class="muted mono">${esc(right)}</span></div>
    <div class="bar ${det ? "indet" : ""}" role="progressbar" aria-label="${esc(stage)}" ${det ? "" : `aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(p * 100)}"`}><i style="${det ? "" : `width:${(p * 100).toFixed(1)}%`}"></i></div>
    ${detail ? `<div class="muted small mono" style="overflow-wrap:anywhere">${esc(detail)}</div>` : ""}
  </div>`;
}
/* Progress for item `id`: only the rail changes unless it is the one on
   screen, and then only its progress block, so scrolling and focus stay put. */
function updateProgress(id) {
  if (id !== S.cur) return keepFocus(renderItems);
  const v = view(id), el = $("#progress");
  if (!v || !el || (!v.job && !v.upload)) return render();
  keepFocus(() => { el.outerHTML = progressBlock(v); renderItems(); });
}

/* Inspect section */
function sectionInspect(v) {
  const ins = v.inspect;
  if (!ins) {
    const busy = v.upload || (v.job && v.job.kind === "inspect");
    return `<section class="card"><div class="card-head"><h2 class="card-title">What's inside</h2></div>
      ${busy ? progressBlock(v) : !v.item.ready ? `<p class="muted">The upload didn't finish. Remove this and import it again.</p>`
        : `<div class="row"><p class="muted">Not inspected.</p><button class="btn secondary sm" type="button" data-act="inspect" ${v.job ? "disabled" : ""}>${v.error ? "Try again" : "Inspect"}</button></div>`}</section>`;
  }
  if (ins.kind === "dir") return inspectDir(v, ins);
  if (ins.kind === "archive") return inspectArchive(v, ins);
  return inspectFile(v, ins);
}
function kv(rows) {
  return `<dl class="kv">${rows.map(([k, val, mono]) => `<div><dt>${esc(k)}</dt><dd class="${mono ? "mono" : ""}">${val}</dd></div>`).join("")}</dl>`;
}
function inspectFile(v, ins) {
  const st = ins.structure || {};
  const rows = [["Format", esc(ins.format_label)], ["Size", `${fmtBytes(ins.size)} <span class="muted small">(${fmtNum(ins.size)} bytes)</span>`]];
  for (const [k, val] of st.summary || []) rows.push([k, esc(typeof val === "number" ? fmtNum(val) : val)]);
  rows.push(["SHA-256", `<span title="${esc(ins.sha256)}">${esc(ins.sha256.slice(0, 16))}…</span>`, true]);
  const regions = st.regions || [];
  const showAll = v.open.regions;
  const shown = showAll ? regions : regions.slice(0, 12);
  return `<section class="card">
    <div class="card-head"><h2 class="card-title">What's inside</h2></div>
    ${kv(rows)}
    ${ins.segments && ins.segments.length ? segmentMap(v, ins) : ""}
    ${regions.length ? `<hr class="divider">
      <div class="row" style="margin-bottom:8px"><b>Structure</b><span class="muted small">${fmtNum(regions.length)} region${regions.length === 1 ? "" : "s"}</span></div>
      <div class="table-wrap scroll"><table><thead><tr><th>Name</th><th>Type</th><th>Shape</th><th class="num">Offset</th><th class="num">Size</th></tr></thead><tbody>
      ${shown.map(r => `<tr><td class="name mono">${esc(r.name)}</td><td>${esc(r.type || "")}</td><td class="mono">${r.shape ? esc(r.shape.join(" × ")) : ""}</td><td class="num mono">${fmtNum(r.start)}</td><td class="num">${fmtBytes(r.end - r.start)}</td></tr>`).join("")}
      </tbody></table></div>
      ${regions.length > 12 ? `<button class="btn ghost sm" type="button" data-toggle="regions" style="margin-top:8px">${showAll ? "Show fewer" : `Show all ${fmtNum(regions.length)}`}</button>` : ""}` : ""}
  </section>`;
}
function segmentMap(v, ins) {
  const total = ins.size, segs = ins.segments;
  const dense = segs.length > 40;
  const order = [];
  for (const s of segs) if (!order.includes(s.label)) order.push(s.label);
  const share = lab => (ins.by_class[lab] || 0) / total;
  const aria = order.map(l => `${CLASS[l]} ${fmtPct(share(l))}`).join(", ");
  const showTable = v.open.segtable;
  return `<hr class="divider">
    <div class="row"><b>File map</b><span class="muted small">What the light AI sees in each 16 KB window${ins.map_sampled ? " (sampled: very large file)" : ""}. Hover a block for details.</span></div>
    <div class="segbar ${dense ? "dense" : ""}" id="segbar" role="img" aria-label="File map: ${esc(aria)}">
      ${segs.map((s, i) => `<div class="blk c-${esc(s.label)} ${LIGHT_FILL.has(s.label) ? "light" : ""}" data-i="${i}" style="flex:${s.end - s.start} 1 0"><span>${esc(CLASS[s.label])}</span></div>`).join("")}
    </div>
    <div class="axis"><span>0</span><span>${fmtBytes(total)}</span></div>
    <ul class="legend">${order.map(l => `<li><i class="c-${esc(l)}"></i>${esc(CLASS[l])} <span class="v">${fmtPct(share(l))} · ${fmtBytes(ins.by_class[l])}</span></li>`).join("")}</ul>
    <button class="btn ghost sm" type="button" data-toggle="segtable" style="margin-top:8px">${showTable ? "Hide table" : "Show as table"}</button>
    ${showTable ? `<div class="table-wrap scroll" style="margin-top:8px"><table><thead><tr><th>Type</th><th class="num">Start</th><th class="num">End</th><th class="num">Size</th><th class="num">Confidence</th></tr></thead><tbody>
      ${segs.map(s => `<tr><td><span class="swatch c-${esc(s.label)}"></span>${esc(CLASS[s.label])}</td><td class="num mono">${fmtNum(s.start)}</td><td class="num mono">${fmtNum(s.end)}</td><td class="num">${fmtBytes(s.end - s.start)}</td><td class="num">${Math.round(s.conf * 100)}%</td></tr>`).join("")}
    </tbody></table></div>` : ""}`;
}
function inspectDir(v, ins) {
  const byFmt = {};
  for (const f of ins.files) { byFmt[f.format] = byFmt[f.format] || { n: 0, size: 0 }; byFmt[f.format].n++; byFmt[f.format].size += f.size; }
  const fmts = Object.entries(byFmt).sort((a, b) => b[1].size - a[1].size);
  const showAll = v.open.dirfiles;
  const files = showAll ? ins.files : ins.files.slice(0, 15);
  return `<section class="card">
    <div class="card-head"><h2 class="card-title">What's inside</h2></div>
    ${kv([["Files", fmtNum(ins.count)], ["Total size", fmtBytes(ins.size)], ...fmts.slice(0, 4).map(([f, x]) => [f, `${fmtNum(x.n)} · ${fmtBytes(x.size)}`])])}
    <hr class="divider">
    <div class="table-wrap scroll"><table><thead><tr><th>File</th><th>Format</th><th class="num">Size</th></tr></thead><tbody>
      ${files.map(f => `<tr><td class="name mono">${esc(f.path)}</td><td>${esc(f.format)}</td><td class="num">${fmtBytes(f.size)}</td></tr>`).join("")}
    </tbody></table></div>
    ${ins.files.length > 15 ? `<button class="btn ghost sm" type="button" data-toggle="dirfiles" style="margin-top:8px">${showAll ? "Show fewer" : `Show all ${fmtNum(ins.files.length)}`}</button>` : ""}
  </section>`;
}
function inspectArchive(v, ins) {
  const o = ins.options || {};
  const mode = o.lossless ? "lossless" : o.aggressive ? "aggressive" : "default";
  return `<section class="card">
    <div class="card-head"><h2 class="card-title">What's inside this archive</h2></div>
    ${kv([["Contains", `${esc(ins.root || "")} <span class="muted small">(${ins.content_kind === "dir" ? "folder" : "file"})</span>`],
          ["Original size", fmtBytes(ins.original_size)], ["Archive size", `${fmtBytes(ins.size)} <span class="muted small">${ratio(ins.original_size, ins.size)} smaller</span>`],
          ["Packed with", `${esc(mode)}${o.lossless ? "" : `, ${fmtQ(o.quality || 0.03)} max error`}`], ["Made by", esc(ins.tool || "")]])}
    <hr class="divider">
    <div class="table-wrap scroll"><table><thead><tr><th>File</th><th class="num">Size</th><th>Restores</th><th>How it was packed</th></tr></thead><tbody>
      ${ins.files.map(f => `<tr><td class="name mono">${esc(f.path)}</td><td class="num">${fmtBytes(f.size)}</td><td>${f.exact ? `<span class="badge ok">${icon("ok", 12)}Exact</span>` : `<span class="badge">≈ Approximate</span>`}</td><td class="muted">${esc(f.method)}</td></tr>`).join("")}
    </tbody></table></div>
  </section>`;
}

/* Check section */
function settingsHTML(disabled, v) {
  const s = S.settings, qi = Math.max(0, QUALITY_STEPS.indexOf(s.quality));
  const lbl = (v && v.inspect && v.inspect.format_label) || "";
  const blend = lbl.startsWith("Blender file");
  const seg = (name, opts, val) => `<div class="seg" role="radiogroup" aria-label="${esc(name)}">${opts.map(([k, l]) =>
    `<label><input type="radio" name="${esc(name)}" value="${k}" ${val === k ? "checked" : ""} ${disabled ? "disabled" : ""}><span>${l}</span></label>`).join("")}</div>`;
  return `<div class="settings">
    <div class="field"><span class="label" id="lbl-mode">What may be approximated</span>
      ${seg("mode", [["default", "Default"], ["aggressive", "Aggressive"], ["lossless", "Lossless"]], s.mode)}
      <span class="hint">${blend ? "Blender files are always packed losslessly, whatever you choose here." : esc(MODES[s.mode])}</span></div>
    <div class="field"><label class="label" for="quality">Max error for approximated parts</label>
      <div class="slider"><input type="range" id="quality" min="0" max="${QUALITY_STEPS.length - 1}" step="1" value="${qi}" ${disabled || s.mode === "lossless" ? "disabled" : ""}
        aria-valuetext="${fmtQ(s.quality)}"><output class="mono" id="quality-out">${fmtQ(s.quality)}</output></div>
      <span class="hint">${s.mode === "lossless" ? "Not used in lossless mode." : "Relative RMS error per tensor. Lower keeps more detail but saves less."}</span></div>
    <div class="field"><span class="label">Compression effort</span>
      ${seg("level", [["fast", "Fast"], ["normal", "Normal"], ["max", "Max"]], s.level)}
      <span class="hint">Max is slowest and smallest.</span></div>
  </div>`;
}
function sectionCheck(v) {
  const busy = !!v.job && v.job.kind === "check";
  const c = v.check;
  return `<section class="card">
    <div class="card-head"><h2 class="card-title">Check</h2>${c ? `<span class="muted small">last run: ${esc(c.settings.mode)}, ${fmtQ(c.settings.quality)}, ${esc(c.settings.level)}</span>` : ""}</div>
    <div class="stack">
      ${settingsHTML(busy, v)}
      <div class="row">
        <button class="btn primary" type="button" data-act="run" ${busy || v.job ? "disabled" : ""}>${icon("play", 14)}${c ? "Check again" : "Run check"}</button>
        <span class="muted small">Packs into a temporary archive, unpacks it, and compares every part with the original. Nothing is saved until you choose.</span>
      </div>
      ${S.workdir ? `<span class="hint">Temporary files go to <span class="mono" style="overflow-wrap:anywhere">${esc(S.workdir)}</span>${v.item.source === "upload" ? ". Uploads keep their names and dates, but a browser can't pass file permissions, so open by path for an archive identical to the command line's." : "."}</span>` : ""}
      ${busy ? progressBlock(v) : ""}
    </div>
  </section>
  ${c && !busy ? results(v, c) : ""}`;
}
function verdict(c) {
  const t = c.totals;
  if (!c.ok) {
    const why = [t.exact_bad ? `${fmtNum(t.exact_bad)} exact part(s) differ.` : "", t.opens_bad ? `${fmtNum(t.opens_bad)} file(s) don't open.` : "",
      t.size_bad ? `${fmtNum(t.size_bad)} file(s) changed size.` : ""].filter(Boolean).join(" ");
    return `<div class="verdict bad">${icon("bad", 18)}Problems found <span class="muted">${why}</span></div>`;
  }
  if (c.warn) {
    const above = (t.approx_bad || 0) + (t.approx_near || 0);
    return `<div class="verdict warn">${icon("warn", 18)}Verified, with warnings <span class="muted">${fmtNum(above)} approximated part(s) came out above the target error${t.approx_bad ? "" : ", by less than 10%"}.</span></div>`;
  }
  return `<div class="verdict ok">${icon("ok", 18)}Verified <span class="muted">Every exact part matches bit for bit${t.approx ? " and every approximated part is within the target error" : ""}.</span></div>`;
}
function results(v, c) {
  const t = c.totals, packed = c.archive.size, orig = c.original_size;
  const exactShare = (t.exact_bytes + t.approx_bytes) ? t.exact_bytes / (t.exact_bytes + t.approx_bytes) : 1;
  const single = c.item_kind === "file";
  const checks = single ? c.files[0].checks : summarizeChecks(c);
  return `<section class="card">
    <div class="card-head"><h2 class="card-title">Result</h2></div>
    <div class="stack">
      ${verdict(c)}
      <div class="stats">
        <div class="stat hero"><div class="lbl">Smaller by</div><div class="val">${ratio(orig, packed)}</div><div class="sub">${fmtBytes(orig)} → ${fmtBytes(packed)}</div></div>
        <div class="stat"><div class="lbl">Archive</div><div class="val">${fmtBytes(packed)}</div><div class="sub">saves ${fmtBytes(Math.max(0, orig - packed))}</div></div>
        <div class="stat"><div class="lbl">Restored exactly</div><div class="val">${fmtPct(exactShare)}</div><div class="sub">of the data, bit for bit</div></div>
        <div class="stat"><div class="lbl">Largest error</div><div class="val">${c.max_err == null ? "None" : fmtPct(c.max_err)}</div><div class="sub">${c.max_err == null ? "nothing approximated" : `target ${fmtQ(c.settings.quality)}`}</div></div>
        <div class="stat"><div class="lbl">Time</div><div class="val">${fmtSecs(c.timing.pack)}</div><div class="sub">to pack · ${fmtSecs(c.timing.unpack)} to unpack</div></div>
      </div>
      <ul class="checks">${checks.map(k => `<li>${icon(k.ok ? "ok" : k.warn ? "warn" : "bad", 16, k.ok ? "ic-ok" : k.warn ? "ic-warn" : "ic-bad")}<span>${esc(k.label)}</span></li>`).join("")}</ul>
      ${saveRow(v, c)}
      <hr class="divider" style="margin:0">
      ${single ? partsTable(v, c.files[0]) : filesTable(v, c)}
    </div>
  </section>`;
}
function summarizeChecks(c) {
  const t = c.totals, n = c.files.length;
  const badOpen = c.files.filter(f => f.checks.some(k => !k.ok && /^Opens/.test(k.label)));
  const out = [
    { ok: true, label: `${fmtNum(n)} file${n === 1 ? "" : "s"} packed and unpacked` },
    { ok: t.exact_bad === 0, label: t.exact_bad === 0 ? `${fmtNum(t.exact_ok)} exact part(s) identical, bit for bit` : `${fmtNum(t.exact_bad)} exact part(s) differ` },
    { ok: badOpen.length === 0, label: badOpen.length === 0 ? "Every restored file opens in its format" : `${badOpen.length} file(s) don't open: ${badOpen.map(f => f.path).slice(0, 3).join(", ")}` },
  ];
  if (t.size_bad) out.push({ ok: false, label: `${fmtNum(t.size_bad)} file(s) changed size` });
  if (t.approx) {
    const near = t.approx_near || 0, bad = t.approx_bad;
    out.push(!near && !bad ? { ok: true, label: `${fmtNum(t.approx)} TurboQuant part(s) within target` }
      : !bad ? { ok: false, warn: true, label: `${fmtNum(t.approx - near)} of ${fmtNum(t.approx)} TurboQuant part(s) within target, ${fmtNum(near)} slightly above (by less than 10%)` }
      : { ok: false, warn: true, label: `${fmtNum(bad + near)} of ${fmtNum(t.approx)} TurboQuant part(s) above target` });
  }
  return out;
}
function saveRow(v, c) {
  const it = v.item;
  const conf = v.confirm;
  const canSave = it.source === "path" && c.ok;
  return `<div class="stack" style="gap:8px">
    <div class="actions">
      ${canSave ? `<button class="btn primary" type="button" data-act="save-archive">${icon("save", 14)}Save .tqz next to the original</button>` : ""}
      <a class="btn ${canSave || !c.ok ? "secondary" : "primary"}" href="${dl(it.id, "archive")}" data-act="downloaded" download>${icon("down", 14)}Download ${esc(c.archive.name)}${c.ok ? "" : " anyway"}</a>
      <a class="btn ghost" href="${dl(it.id, "restored")}" download>Download the restored copy</a>
    </div>
    ${conf ? `<div class="alert warn" role="alert">${icon("warn", 18)}<div class="grow">${esc(conf.path)} already exists.</div><button class="btn secondary sm" type="button" data-act="overwrite">Replace it</button><button class="btn ghost sm" type="button" data-act="cancel-overwrite">Cancel</button></div>` : ""}
  </div>`;
}
function howBadge(r) {
  if (r.how === "turboquant") return `<span class="badge">≈ TurboQuant · ${(+r.bits).toFixed(2)} bits</span>`;
  if (r.how === "stored") return `<span class="badge quiet">Stored as-is</span>`;
  if (r.how === "nested") return `<span class="badge">≈ Nested archive</span>`;
  const extra = r.codec && r.codec !== "shared stream" ? ` · ${r.codec}${r.filter ? " + " + filterName(r.filter) : ""}` : "";
  return `<span class="badge ok">${icon("ok", 12)}Exact${esc(extra)}</span>`;
}
function filterName(f) {
  if (f.includes("d")) return "delta";
  if (f.includes("c")) return "columns";
  if (f.includes("s")) return "shuffle";
  return f;
}
function errCell(r) {
  if (r.how !== "turboquant") return r.ok ? `<span class="muted">0</span>` : `<span class="ic-bad">${icon("bad", 14)} differs</span>`;
  const cls = r.ok ? "" : "ic-warn";
  return `<span class="${cls}">${r.ok ? "" : icon("warn", 14)} ${fmtPct(r.err)}</span> <span class="muted small">/ ${fmtQ(r.target)}</span>`;
}
function partsTable(v, f) {
  const rows = f.rows;
  return `<div class="row"><b>Every part of the file</b><span class="muted small">${f.rows_total > rows.length ? `the ${fmtNum(rows.length)} largest of ${fmtNum(f.rows_total)} parts` : `${fmtNum(rows.length)} part${rows.length === 1 ? "" : "s"}`}, in file order</span></div>
    <div class="table-wrap scroll"><table><thead><tr><th>Part</th><th class="num">Offset</th><th class="num">Size</th><th>Treatment</th><th class="num">Error</th></tr></thead><tbody>
    ${rows.map(r => `<tr><td class="name mono">${esc(r.label || "—")}</td><td class="num mono">${fmtNum(r.offset)}</td><td class="num">${fmtBytes(r.size)}</td><td>${howBadge(r)}</td><td class="num">${errCell(r)}</td></tr>`).join("")}
    </tbody></table></div>`;
}
function filesTable(v, c) {
  return `<div class="row"><b>Every file</b><span class="muted small">Select a row to see its parts.</span></div>
    <div class="table-wrap scroll"><table><thead><tr><th>File</th><th>Format</th><th class="num">Size</th><th class="num">Packed</th><th>Result</th><th class="num">Largest error</th></tr></thead><tbody>
    ${c.files.map((f, i) => {
      const bad = f.checks.some(k => !k.ok && !k.warn), warn = f.checks.some(k => k.warn);
      const status = f.duplicate ? `<span class="badge quiet">Duplicate, stored once</span>` : bad ? `<span class="badge bad">${icon("bad", 12)}Problem</span>`
        : warn ? `<span class="badge warn">${icon("warn", 12)}Above target</span>` : f.exact ? `<span class="badge ok">${icon("ok", 12)}Exact</span>` : `<span class="badge">≈ Within target</span>`;
      const open = v.open["f" + i];
      return `<tr class="expandable" data-toggle="f${i}" tabindex="0" aria-expanded="${!!open}"><td class="name mono">${esc(f.path)}</td><td>${esc(f.format)}</td><td class="num">${fmtBytes(f.size)}</td><td class="num">${f.duplicate ? "—" : fmtBytes(f.packed)}</td><td>${status}</td><td class="num">${f.max_err == null ? "—" : fmtPct(f.max_err)}</td></tr>
        ${open ? `<tr class="sub"><td colspan="6"><ul class="checks" style="margin-bottom:8px">${f.checks.map(k => `<li>${icon(k.ok ? "ok" : k.warn ? "warn" : "bad", 14, k.ok ? "ic-ok" : k.warn ? "ic-warn" : "ic-bad")}<span class="small">${esc(k.label)}</span></li>`).join("")}</ul>${partsTable(v, f)}</td></tr>` : ""}`;
    }).join("")}
    </tbody></table></div>`;
}

/* Unpack section (.tqz) */
function sectionUnpack(v) {
  const busy = !!v.job && v.job.kind === "unpack";
  const c = v.check;
  return `<section class="card">
    <div class="card-head"><h2 class="card-title">Unpack</h2></div>
    <div class="stack">
      <div class="row"><button class="btn primary" type="button" data-act="run" ${v.job ? "disabled" : ""}>${icon("play", 14)}${c ? "Unpack again" : "Unpack and verify"}</button>
        <span class="muted small">Restores into a temporary folder and checks every exact file against its stored checksum.</span></div>
      ${busy ? progressBlock(v) : ""}
      ${c && !busy ? `
        ${unpackVerdict(c)}
        <div class="actions">
          ${v.item.source === "path" ? `<button class="btn primary" type="button" data-act="save-restored">${icon("save", 14)}Save next to the archive</button>` : ""}
          <a class="btn ${v.item.source === "path" ? "secondary" : "primary"}" href="${dl(v.item.id, "restored")}" download>${icon("down", 14)}Download ${esc(c.restored_name)}${c.restored_is_dir ? ".zip" : ""}</a>
        </div>
        ${v.confirm ? `<div class="alert warn" role="alert">${icon("warn", 18)}<div class="grow">${esc(v.confirm.path)} already exists.</div><button class="btn secondary sm" type="button" data-act="overwrite">Replace it</button><button class="btn ghost sm" type="button" data-act="cancel-overwrite">Cancel</button></div>` : ""}
        <div class="table-wrap scroll"><table><thead><tr><th>File</th><th class="num">Size</th><th>Check</th></tr></thead><tbody>
          ${c.files.map(f => `<tr><td class="name mono">${esc(f.path)}</td><td class="num">${fmtBytes(f.size)}</td><td>${f.verified ? `<span class="badge ok">${icon("ok", 12)}Checksum matches</span>` : f.exact ? `<span class="badge ok">Exact</span>` : `<span class="badge">≈ Approximate by design</span>`}</td></tr>`).join("")}
        </tbody></table></div>` : ""}
    </div>
  </section>`;
}

function unpackVerdict(c) {
  const n = c.files.length, ver = c.files.filter(f => f.verified).length, exact = c.files.filter(f => f.exact).length;
  let msg;
  if (ver === n) msg = `${n === 1 ? "The file matches its" : `All ${fmtNum(n)} files match their`} original checksum${n === 1 ? "" : "s"}, bit for bit.`;
  else if (exact === 0) msg = `This archive was packed with approximation, so ${n === 1 ? "the file comes" : "files come"} back within its error target rather than bit for bit.`;
  else msg = `${fmtNum(ver)} of ${fmtNum(n)} files match their original checksums; the rest were approximated by design.`;
  return `<div class="verdict ok">${icon("ok", 18)}Unpacked in ${fmtSecs(c.seconds)} <span class="muted">${esc(msg)}</span></div>`;
}

/* ── After render: wire up the bits that need it ─────────────────────── */
function afterRender(v) {
  const bar = $("#segbar");
  if (bar && v.inspect) {
    const segs = v.inspect.segments, total = v.inspect.size;
    for (const blk of bar.children) {           // label only blocks wide enough to hold it
      const sp = blk.firstElementChild;
      if (sp && sp.offsetWidth + 12 > blk.offsetWidth) sp.remove();
    }
    bar.onmousemove = e => {
      const b = e.target.closest(".blk");
      if (!b) return hideTip();
      const s = segs[+b.dataset.i];
      showTip(`<b>${esc(CLASS[s.label])}</b>${fmtBytes(s.end - s.start)} · ${fmtPct((s.end - s.start) / total)} of the file<br>bytes ${fmtNum(s.start)} – ${fmtNum(s.end)}<br>${Math.round(s.conf * 100)}% confidence`, e.clientX, e.clientY);
    };
    bar.onmouseleave = hideTip;
  }
}

/* ── Events ───────────────────────────────────────────────────────────── */
document.addEventListener("click", e => {
  const sel = e.target.closest("[data-select]");
  if (sel) return select(sel.dataset.select);
  const tg = e.target.closest("[data-toggle]");
  if (tg && S.cur) { const v = view(S.cur); v.open[tg.dataset.toggle] = !v.open[tg.dataset.toggle]; return render(); }
  const a = e.target.closest("[data-act]");
  if (!a) return;
  const act = a.dataset.act;
  if (act === "pick-file") $("#file-input").click();
  else if (act === "pick-folder") $("#folder-input").click();
  else if (act === "run") runCheck();
  else if (act === "inspect") reinspect();
  else if (act === "remove") removeItem(S.cur);
  else if (act === "save-archive") save("archive");
  else if (act === "save-restored") save("restored");
  else if (act === "overwrite") { const v = view(S.cur); save(v.confirm.what, true); }
  else if (act === "cancel-overwrite") { view(S.cur).confirm = null; render(); }
  else if (act === "downloaded") { const v = view(S.cur); v.saved = true; setTimeout(renderSteps, 0); }
});
document.addEventListener("keydown", e => {
  const tg = e.target.closest && e.target.closest("tr[data-toggle]");
  if (tg && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); tg.click(); }
});
document.addEventListener("change", e => {
  const t = e.target;
  if (t.name === "mode" || t.name === "level") { S.settings[t.name] = t.value; store.set("settings", S.settings); render(); }
});
document.addEventListener("input", e => {
  if (e.target.id === "quality") {
    S.settings.quality = QUALITY_STEPS[+e.target.value];
    store.set("settings", S.settings);
    $("#quality-out").textContent = fmtQ(S.settings.quality);
    e.target.setAttribute("aria-valuetext", fmtQ(S.settings.quality));
  }
});
$("#pick-file").onclick = () => $("#file-input").click();
$("#pick-folder").onclick = () => $("#folder-input").click();
$("#file-input").onchange = e => {
  const f = e.target.files[0];
  if (f) importUpload(f.name, "file", [{ rel: f.name, file: f }]);
  e.target.value = "";
};
$("#folder-input").onchange = e => {
  const list = [...e.target.files];
  if (!list.length) return;
  const top = (list[0].webkitRelativePath || list[0].name).split("/")[0];
  importUpload(top, "dir", list.map(f => ({ rel: (f.webkitRelativePath || f.name).split("/").slice(1).join("/") || f.name, file: f })));
  e.target.value = "";
};
$("#path-form").onsubmit = e => {
  e.preventDefault();
  const p = $("#path").value.trim();
  if (p) { importPath(p); $("#path").value = ""; }
};
let dragDepth = 0;
window.addEventListener("dragenter", e => { if (e.dataTransfer && [...e.dataTransfer.types].includes("Files")) { dragDepth++; document.body.classList.add("dragging"); } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); } });
window.addEventListener("dragover", e => e.preventDefault());
window.addEventListener("drop", async e => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dragging");
  if (!e.dataTransfer) return;
  try {
    for (const g of await filesFromDrop(e.dataTransfer)) {
      if (g.files.length) importUpload(g.name, g.kind, g.files);
      else toast(`${g.name} is empty`, true);
    }
  } catch (err) { toast("Couldn't read what was dropped: " + err.message, true); }
});

/* Theme: system → light → dark */
const THEMES = ["system", "light", "dark"];
function applyTheme(t) {
  if (t === "system") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", t);
  $("#theme").textContent = "Theme: " + t;
}
let theme = store.get("theme", "system");
if (!THEMES.includes(theme)) theme = "system";
applyTheme(theme);
$("#theme").onclick = () => { theme = THEMES[(THEMES.indexOf(theme) + 1) % 3]; store.set("theme", theme); applyTheme(theme); };

/* Restore items from this server session (e.g. after a page reload) */
(async () => {
  try {
    const r = await api("GET", "/items");
    S.workdir = r.workdir || "";
    for (const it of r.items.reverse()) {
      const v = addView(it);
      const d = await api("GET", `/items/${it.id}`);
      v.inspect = d.inspect; v.check = d.check;
    }
    S.cur = S.order[0] || null;
    for (const id of S.order) {          // jobs that were running when the page reloaded
      const it = view(id).item;
      if (it.busy && it.job) { try { watch(id, await api("GET", `/jobs/${it.job}`)); } catch (_) {} }
    }
  } catch (_) { /* fresh session */ }
  render();
})();
})();
</script>
</body>
</html>
"""


# ############################################################################
#  Command line
# ############################################################################

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="optima", description="Check, compress and optimize anything with Universal TurboQuant "
        "and a light local AI. With no command, opens the interface.")
    sub = ap.add_subparsers(dest="cmd")
    u = sub.add_parser("ui", help="open the interface in your browser (the default)")
    u.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: any free port)")
    u.add_argument("--no-browser", action="store_true", help="print the link instead of opening a browser")
    u.add_argument("--threads", type=int, default=0, help="worker threads for packing (default: all cores)")
    u.add_argument("--workdir", help="folder for test archives and restored copies "
                   "(default: a new folder in the system temp folder, removed on exit)")
    p = sub.add_parser("pack", help="pack a file or folder")
    p.add_argument("input")
    p.add_argument("-o", "--output")
    p.add_argument("-q", "--quality", type=float, default=0.03,
                   help="max relative RMS error for TurboQuant parts (default 0.03 = 3%%)")
    p.add_argument("--lossless", action="store_true", help="never lossy; bit-exact restore")
    p.add_argument("--aggressive", action="store_true",
                   help="also TurboQuant meshes, audio and AI-detected floats in unknown files")
    p.add_argument("--level", choices=["fast", "normal", "max"], default="normal")
    p.add_argument("--portable", action="store_true", help="stdlib codecs only (no zstd)")
    p.add_argument("--min-elems", type=int, default=16384,
                   help="smaller tensors stay lossless (default 16384)")
    p.add_argument("--ai-weights", help="custom light-AI weights (.npz from train-ai)")
    p.add_argument("--threads", type=int, default=0,
                   help="worker threads (default: one per CPU core); output is identical for any value")
    up = sub.add_parser("unpack", help="restore an archive")
    up.add_argument("archive")
    up.add_argument("-o", "--output")
    up.add_argument("--no-verify", action="store_true")
    up.add_argument("--threads", type=int, default=0)
    up.add_argument("--plain", action="store_true",
                    help="restore files that were unwrapped from zstd (e.g. compressed .blend files) uncompressed; "
                         "use if this computer's zstd can't rebuild the original bytes")
    i = sub.add_parser("info", help="describe an archive")
    i.add_argument("archive")
    s = sub.add_parser("scan", help="show how the light AI segments a file")
    s.add_argument("file")
    s.add_argument("--ai-weights")
    sub.add_parser("selftest", help="check the TurboQuant core against the paper's numbers")
    t = sub.add_parser("train-ai", help="retrain the light AI")
    t.add_argument("--out", default="optima_ai.npz")
    t.add_argument("--per-class", type=int, default=1200)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if a.cmd in (None, "ui"):
        serve(getattr(a, "port", 0), not getattr(a, "no_browser", False),
              getattr(a, "threads", 0), getattr(a, "workdir", None))
    elif a.cmd == "pack":
        opts = Options(quality=a.quality, lossless=a.lossless, aggressive=a.aggressive,
                       level=a.level, portable=a.portable, min_elems=a.min_elems,
                       ai_weights=a.ai_weights, threads=a.threads)
        pack(a.input, a.output, opts)
    elif a.cmd == "unpack":
        dest = unpack(a.archive, a.output, verify=not a.no_verify, threads=a.threads, plain=a.plain)
        print(f"restored -> {dest}")
    elif a.cmd == "info":
        info(a.archive)
    elif a.cmd == "scan":
        scan(a.file, a.ai_weights)
    elif a.cmd == "selftest":
        sys.exit(0 if _selftest() else 1)
    elif a.cmd == "train-ai":
        w, acc = train_light_ai(seed=a.seed, per_class=a.per_class)
        np.savez_compressed(a.out, **w)
        print(f"saved {a.out} (val acc {acc:.3f})")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:              # output piped into e.g. `head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
