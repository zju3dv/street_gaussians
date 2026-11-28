import importlib
import math
import sys
import types
from unittest.mock import patch


class _FakeArray:
    def __init__(self, data):
        self._data = data

    @property
    def shape(self):
        if not isinstance(self._data, list):
            return ()
        if not self._data:
            return (0,)
        if isinstance(self._data[0], list):
            return (len(self._data), len(self._data[0]))
        return (len(self._data),)

    @property
    def T(self):
        rows, cols = self.shape
        return _FakeArray(
            [[self._data[r][c] for r in range(rows)] for c in range(cols)]
        )

    def __getitem__(self, idx):
        if isinstance(idx, tuple) and len(idx) == 2:
            r_idx, c_idx = idx
            rows = self._select_rows(r_idx)
            if isinstance(c_idx, int):
                return _FakeArray([row[c_idx] for row in rows])
            if isinstance(c_idx, slice):
                return _FakeArray([row[c_idx] for row in rows])
        if isinstance(idx, list):
            return _FakeArray([row for row, keep in zip(self._data, idx) if keep])
        if isinstance(idx, _FakeArray):
            if idx._data and isinstance(idx._data[0], list):
                return _FakeArray(
                    [
                        val
                        for r_vals, r_mask in zip(self._data, idx._data)
                        for val, keep in zip(r_vals, r_mask)
                        if keep
                    ]
                )
            return _FakeArray([row for row, keep in zip(self._data, idx._data) if keep])
        val = self._data[idx]
        if isinstance(val, list):
            return _FakeArray(val)
        return val

    def _select_rows(self, r_idx):
        if r_idx is Ellipsis or isinstance(r_idx, slice):
            return self._data[slice(None) if r_idx is Ellipsis else r_idx]
        if isinstance(r_idx, _FakeArray):
            return [row for row, keep in zip(self._data, r_idx._data) if keep]
        return self._data[r_idx]

    def __matmul__(self, other):
        a = self._data
        b = other._data
        return _FakeArray(
            [
                [
                    sum(row[k] * b[k][j] for k in range(len(row)))
                    for j in range(len(b[0]))
                ]
                for row in a
            ]
        )

    def __truediv__(self, other):
        b = other._data
        return _FakeArray(
            [
                [row[j] / b[i][0] for j in range(len(row))]
                for i, row in enumerate(self._data)
            ]
        )

    def __gt__(self, val):
        if self._data and isinstance(self._data[0], list):
            return _FakeArray([[x > val for x in row] for row in self._data])
        return _FakeArray([x > val for x in self._data])

    def __ge__(self, val):
        return _FakeArray([x >= val for x in self._data])

    def __lt__(self, val):
        return _FakeArray([x < val for x in self._data])

    def __and__(self, other):
        return _FakeArray([a and b for a, b in zip(self._data, other._data)])

    def __ne__(self, val):
        return _FakeArray([x != val for x in self._data])

    def reshape(self, *shape):
        if len(shape) == 1 and shape[0] == -1:
            if self._data and isinstance(self._data[0], list):
                return _FakeArray([x for row in self._data for x in row])
            return _FakeArray(list(self._data))
        if len(shape) == 2:
            h, w = shape
            flat = list(self._data)
            return _FakeArray([flat[r * w : (r + 1) * w] for r in range(h)])
        return self

    def round(self):
        return _FakeArray([[round(x) for x in row] for row in self._data])

    def astype(self, dtype):
        if dtype is int:
            if self._data and isinstance(self._data[0], list):
                return _FakeArray([[int(x) for x in row] for row in self._data])
            return _FakeArray([int(x) for x in self._data])
        return _FakeArray(list(self._data))

    def __setitem__(self, idx, val):
        if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[0], slice):
            col = idx[1]
            for r, v in enumerate(val._data):
                self._data[r][col] = v
        elif isinstance(idx, _FakeArray):
            if idx._data and isinstance(idx._data[0], list):
                v_iter = iter(val._data)
                for r_idx, r_mask in enumerate(idx._data):
                    for c_idx, keep in enumerate(r_mask):
                        if keep:
                            self._data[r_idx][c_idx] = next(v_iter)
            else:
                for i, flag in enumerate(idx._data):
                    if flag:
                        self._data[i] = val


class _FakeNpz(dict):
    def __getitem__(self, key):
        if key not in self:
            raise KeyError(f"{key} is not a file in the archive")
        return super().__getitem__(key)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _build_fake_modules(pts3d_dict, saved_depths):
    np_mod = types.ModuleType("numpy")
    np_mod.float32 = float
    np_mod.int32 = int
    np_mod.bool_ = bool

    def _array(obj):
        return _FakeArray(obj)

    def _loadtxt(path):
        if "intrinsics" in path:
            return [100.0, 100.0, 5.0, 5.0]
        return _FakeArray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    def _ones_like(arr):
        return _FakeArray([[1.0] for _ in arr._data])

    def _ones(shape):
        return _FakeArray([[1.0] * shape[1] for _ in range(shape[0])])

    def _concatenate(arrs, axis=-1):
        a, b = arrs
        return _FakeArray([ra + rb for ra, rb in zip(a._data, b._data)])

    def _clip(arr, lo, hi):
        return _FakeArray([max(lo, min(hi, x)) for x in arr._data])

    def _minimum_at(target, indices, values):
        for idx, val in zip(indices._data, values._data):
            target._data[idx] = min(target._data[idx], val)

    def _finfo(dtype):
        return types.SimpleNamespace(max=1e12)

    class _MinOps:
        @staticmethod
        def at(target, indices, values):
            _minimum_at(target, indices, values)

    np_mod.array = _array
    np_mod.loadtxt = _loadtxt
    np_mod.load = lambda path, allow_pickle=True: _FakeNpz(
        pointcloud=types.SimpleNamespace(item=lambda: pts3d_dict)
    )
    np_mod.save = lambda path, data: saved_depths.append((path, data))
    np_mod.ones_like = _ones_like
    np_mod.ones = _ones
    np_mod.concatenate = _concatenate
    np_mod.clip = _clip
    np_mod.minimum = _MinOps
    np_mod.finfo = _finfo
    np_mod.linalg = types.SimpleNamespace(inv=lambda m: m)

    # Patch _FakeArray arithmetic for 1D/2D scalar multiplication and index addition
    def _mul(self, other):
        if self._data and isinstance(self._data[0], list):
            return _FakeArray([[x * other for x in row] for row in self._data])
        return _FakeArray([x * other for x in self._data])

    def _rmul(self, other):
        return _mul(self, other)

    def _add(self, other):
        return _FakeArray([a + b for a, b in zip(self._data, other._data)])

    _FakeArray.__mul__ = _mul
    _FakeArray.__rmul__ = _rmul
    _FakeArray.__add__ = _add

    class _FakeImage:
        shape = (10, 10, 3)

        def __getitem__(self, idx):
            return _FakeArray([[0.0] * 10 for _ in range(10)])

    cv2_mod = types.ModuleType("cv2")
    cv2_mod.imread = lambda path: _FakeImage()
    cv2_mod.imwrite = lambda path, img: None

    glob_mod = types.ModuleType("glob")
    glob_mod.glob = lambda pattern: (
        ["/tmp/datadir/images/000000_0.png"] if pattern.endswith("*.png") else []
    )

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda it, **kw: it

    img_utils_mod = types.ModuleType("lib.utils.img_utils")
    img_utils_mod.visualize_depth_numpy = lambda d: (d, None)

    return {
        "numpy": np_mod,
        "cv2": cv2_mod,
        "glob": glob_mod,
        "tqdm": tqdm_mod,
        "lib.utils.img_utils": img_utils_mod,
    }


def test_generate_lidar_depth_projects_when_camera_projection_missing(tmp_path):
    pts3d_dict = {0: _FakeArray([[0.0, 0.0, 5.0], [1.0, 1.0, -2.0]])}
    saved_depths = []
    fake_modules = _build_fake_modules(pts3d_dict, saved_depths)

    with (
        patch.dict(sys.modules, fake_modules),
        patch("os.makedirs"),
    ):
        sys.modules.pop("script.waymo.generate_lidar_depth", None)
        mod = importlib.import_module("script.waymo.generate_lidar_depth")
        mod.generate_lidar_depth(str(tmp_path))

    assert len(saved_depths) == 1
    _, depth_dict = saved_depths[0]
    assert depth_dict["value"]._data == [5.0]
    assert math.isclose(depth_dict["mask"]._data[5][5], True)
