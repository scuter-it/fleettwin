import base64
import math

import pytest
import torch

from fleettwin.npz import parse_npy, npy_bytes, read_npz, read_npz_once, write_npz

# savez_compressed(f8=[[0.1, -2.5, 1e300], [pi, 0.0, -0.0]], f4=float32 [1.5, 0.1, -3.25],
# i8=-(2**40), i4=int32 [[1, -2], [3, 2**31 - 1]], b1=[True, False, True],
# cells=["881f1d4887fffff", "881f1d4881fffff"], names=[["è", "fair"], ["a", ""]],
# source_json='{"città": "Milano"}', fortran=asfortranarray(arange(6).reshape(2, 3))),
# written by NumPy 2.5.3 and kept here so the tests need no NumPy.
NUMPY_NPZ = base64.b64decode(
    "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"
    "UEsFBgAAAAAJAAkA6AEAABoFAAAAAA=="
)


def test_reads_an_npz_written_by_NumPy(tmp_path):
    path = tmp_path / "reference.npz"
    path.write_bytes(NUMPY_NPZ)
    a = read_npz(path)
    assert a["f8"].dtype == torch.float64 and a["f8"].shape == (2, 3)
    assert a["f8"].tolist() == [[0.1, -2.5, 1e300], [math.pi, 0.0, -0.0]]
    assert math.copysign(1, a["f8"][1, 2]) == -1
    assert a["f4"].dtype == torch.float32
    assert torch.equal(a["f4"], torch.tensor([1.5, 0.1, -3.25], dtype=torch.float32))
    assert a["i8"].dtype == torch.int64 and a["i8"].shape == () and int(a["i8"]) == -(2**40)
    assert a["i4"].dtype == torch.int32 and a["i4"].tolist() == [[1, -2], [3, 2**31 - 1]]
    assert a["b1"].dtype == torch.bool and a["b1"].tolist() == [True, False, True]
    assert a["cells"] == ["881f1d4887fffff", "881f1d4881fffff"]
    assert a["names"] == [["è", "fair"], ["a", ""]]
    assert a["source_json"] == '{"città": "Milano"}'
    assert torch.equal(a["fortran"], torch.arange(6).reshape(2, 3))


def test_write_then_read_round_trip(tmp_path):
    values = {
        "f8": torch.tensor([[0.25, -1e-300], [3.0, 7.5]], dtype=torch.float64),
        "f4": torch.tensor([0.1, 2.0], dtype=torch.float32),
        "i8": torch.tensor([-(2**62), 5]), "i4": torch.tensor([7], dtype=torch.int32),
        "b1": torch.tensor([[True], [False]]), "scalar": 3, "empty": torch.zeros((0, 4)),
        "strings": ["a", "bcd", ""], "text": '{"k": "v"}',
    }
    path = tmp_path / "round.npz"
    write_npz(path, compress=True, **values)
    back = read_npz(path)
    for name, value in values.items():
        if isinstance(value, torch.Tensor):
            assert back[name].dtype == value.dtype and torch.equal(back[name], value), name
    assert int(back["scalar"]) == 3 and back["scalar"].dtype == torch.int64
    assert back["strings"] == ["a", "bcd", ""] and back["text"] == '{"k": "v"}'


def test_header_layout_matches_the_npy_format():
    raw = npy_bytes(torch.zeros(3, dtype=torch.float64))
    header_end = raw.index(b"\n") + 1
    assert header_end % 64 == 0
    assert raw[10:header_end].startswith(b"{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }")


@pytest.mark.parametrize("raw, message", [
    (b"not an array", "not a .npy"),
    (npy_bytes(torch.zeros(2)).replace(b"'<f4'", b"'<c8'"), "unsupported dtype"),
    (npy_bytes(torch.zeros(4))[:-3], "truncated"),
])
def test_bad_npy_is_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_npy(raw)


def test_read_once_reads_a_file_again_only_when_it_changes(tmp_path, monkeypatch):
    import fleettwin.npz as npz
    reads = []
    real = npz.read_npz
    monkeypatch.setattr(npz, "read_npz", lambda p: (reads.append(str(p)), real(p))[1])
    path = tmp_path / "model.npz"
    write_npz(path, a=torch.tensor([1, 2, 3]), name="x")
    first, second = read_npz_once(path), read_npz_once(str(path))
    assert len(reads) == 1 and first["a"] is second["a"] and second["name"] == "x"
    assert first.keys() == read_npz(path).keys() and torch.equal(first["a"], read_npz(path)["a"])
    first.pop("name")                                    # the caller's dict is its own
    assert "name" in read_npz_once(path)
    write_npz(path, a=torch.tensor([1, 2, 4]), name="x")   # same path, same size, other values
    assert read_npz_once(path)["a"].tolist() == [1, 2, 4] and len(reads) == 2
    other = tmp_path / "other.npz"
    write_npz(other, a=torch.tensor([9]))
    assert read_npz_once(other)["a"].tolist() == [9] and len(reads) == 3
