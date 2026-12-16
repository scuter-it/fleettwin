"""Read and write NumPy .npz files with PyTorch only.

An .npz file is a zip archive with one .npy file per array. A .npy file is a
magic string, a version, a header (a Python dict literal with 'descr',
'fortran_order' and 'shape') and the raw little-endian data. World model
files are written by NumPy in the upstream mapper; FleetTwin reads them
without NumPy.

Numeric arrays become CPU tensors with the same dtype. Unicode string arrays
('<U..') become Python values: a str for a 0-d array, otherwise (nested)
lists of str, like ndarray.tolist().
"""

from __future__ import annotations

import ast
import ctypes
import os
import struct
import sys
import zipfile

import torch

MAGIC = b"\x93NUMPY"

# NumPy type code (without byte order) -> torch dtype.
_DTYPES = {
    "f8": torch.float64, "f4": torch.float32,
    "i8": torch.int64, "i4": torch.int32, "i2": torch.int16, "i1": torch.int8,
    "u1": torch.uint8, "b1": torch.bool,
}
_CODES = {v: k for k, v in _DTYPES.items()}


def _parse_header(raw: bytes, name: str):
    if raw[:6] != MAGIC:
        raise ValueError(f"{name}: not a .npy file")
    major = raw[6]
    if major == 1:
        (hlen,), start = struct.unpack("<H", raw[8:10]), 10
    elif major in (2, 3):
        (hlen,), start = struct.unpack("<I", raw[8:12]), 12
    else:
        raise ValueError(f"{name}: unsupported .npy version {major}")
    header = ast.literal_eval(raw[start:start + hlen].decode("utf8" if major == 3 else "latin1"))
    if not isinstance(header, dict) or not {"descr", "fortran_order", "shape"} <= header.keys():
        raise ValueError(f"{name}: invalid .npy header")
    return header["descr"], bool(header["fortran_order"]), tuple(header["shape"]), start + hlen


def _strings(data: bytes, width: int, count: int) -> list:
    size = 4 * width
    return [data[i * size:(i + 1) * size].decode("utf-32-le").rstrip("\x00") for i in range(count)]


def _nest(flat: list, shape: tuple):
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return flat
    step = len(flat) // shape[0] if shape[0] else 0
    return [_nest(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def _from_fortran(x, shape):
    """Data stored column-major: read with the reversed shape, then transpose."""
    return x.reshape(shape[::-1]).permute(*reversed(range(len(shape)))).contiguous()


def parse_npy(raw: bytes, name: str = "array"):
    """Decode one .npy payload into a tensor (numbers) or str / list (unicode)."""
    descr, fortran, shape, offset = _parse_header(raw, name)
    if not isinstance(descr, str) or len(descr) < 3:
        raise ValueError(f"{name}: unsupported dtype {descr!r}")
    order, code = descr[0], descr[1:]
    count = 1
    for n in shape:
        count *= n
    data = raw[offset:]

    if code.startswith("U"):
        if order not in "<|":
            raise ValueError(f"{name}: big-endian strings are not supported")
        width = int(code[1:])
        if len(data) < 4 * width * count:
            raise ValueError(f"{name}: truncated data")
        flat = _strings(data, width, count)
        if fortran and len(shape) > 1:
            idx = _from_fortran(torch.arange(count), shape).reshape(-1).tolist()
            flat = [flat[i] for i in idx]
        return _nest(flat, shape)

    dtype = _DTYPES.get(code)
    if dtype is None:
        raise ValueError(f"{name}: unsupported dtype {descr!r}")
    itemsize = torch.empty((), dtype=dtype).element_size()
    if order == ">" and itemsize > 1:
        raise ValueError(f"{name}: big-endian data is not supported")
    if sys.byteorder != "little" and itemsize > 1:
        raise ValueError("Reading .npy data needs a little-endian machine")
    nbytes = itemsize * count
    if len(data) < nbytes:
        raise ValueError(f"{name}: truncated data")
    if count == 0:
        return torch.empty(shape, dtype=dtype)
    x = torch.frombuffer(bytearray(data[:nbytes]), dtype=dtype)
    if fortran and len(shape) > 1:
        return _from_fortran(x, shape)
    return x.reshape(shape)


def read_npz(path) -> dict:
    """All arrays of an .npz file (compressed or not), by name."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            name = member[:-4] if member.endswith(".npy") else member
            out[name] = parse_npy(zf.read(member), name)
    return out


_LAST_READ: tuple | None = None   # (path, fingerprint, arrays) of the last file read_npz_once read


def read_npz_once(path) -> dict:
    """read_npz, without reading again the file it read last.

    Simulating a month builds one World per day from the same world model file, and reading
    the file is most of what building a World costs. The file is recognised by its path and
    by the checksum the zip archive stores for each array, so a file rewritten in place is
    read again. Only the last file is kept. The arrays are shared between calls: treat them
    as read-only.
    """
    global _LAST_READ
    path = os.fspath(path)
    with zipfile.ZipFile(path) as zf:
        fingerprint = tuple((i.filename, i.CRC, i.file_size) for i in zf.infolist())
    if _LAST_READ is None or _LAST_READ[:2] != (path, fingerprint):
        _LAST_READ = (path, fingerprint, read_npz(path))
    return dict(_LAST_READ[2])


def _encode(value):
    """(descr, shape, bytes) of a tensor, a number, a bool, a str or a list of str."""
    if isinstance(value, str) or (isinstance(value, (list, tuple)) and value
                                  and all(isinstance(v, str) for v in value)):
        flat = [value] if isinstance(value, str) else list(value)
        shape = () if isinstance(value, str) else (len(flat),)
        width = max(1, max(len(s) for s in flat))
        data = b"".join(s.ljust(width, "\x00").encode("utf-32-le") for s in flat)
        return f"<U{width}", shape, data
    t = value if isinstance(value, torch.Tensor) else torch.tensor(value)
    t = t.detach().cpu().contiguous()
    code = _CODES.get(t.dtype)
    if code is None:
        raise ValueError(f"Unsupported dtype {t.dtype}")
    data = ctypes.string_at(t.data_ptr(), t.numel() * t.element_size()) if t.numel() else b""
    return ("|" if t.element_size() == 1 else "<") + code, tuple(t.shape), data


def npy_bytes(value) -> bytes:
    """A version 1.0 .npy payload, laid out as NumPy writes it."""
    descr, shape, data = _encode(value)
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {tuple(shape)!r}, }}"
    pad = 64 - (len(MAGIC) + 4 + len(header) + 1) % 64
    header = (header + " " * (pad % 64) + "\n").encode("latin1")
    return MAGIC + b"\x01\x00" + struct.pack("<H", len(header)) + header + data


def write_npz(path, compress: bool = False, **arrays) -> None:
    """Write arrays (tensors, numbers, str or lists of str) to an .npz file."""
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, "w", compression=mode) as zf:
        for name, value in arrays.items():
            zf.writestr(name + ".npy", npy_bytes(value))
