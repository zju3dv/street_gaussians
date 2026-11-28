import importlib
import json
import os
import sys
import types
from unittest.mock import patch


class _FakeArray:
    def __init__(self, data):
        self._data = data

    @property
    def shape(self):
        if isinstance(self._data, list) and self._data:
            if isinstance(self._data[0], list):
                return (len(self._data), len(self._data[0]))
            return (len(self._data),)
        return (0,)

    @property
    def T(self):
        return self

    def reshape(self, *s):
        return self

    def astype(self, t):
        return self

    def min(self):
        return 0.0

    def max(self):
        return 0.0

    def __matmul__(self, other):
        return self

    def __rsub__(self, other):
        return self

    def __sub__(self, other):
        if isinstance(self._data, list):
            return _FakeArray([x - other for x in self._data])
        return self

    def __getitem__(self, item):
        if isinstance(item, tuple):
            return self
        if isinstance(item, int):
            return self._data[item]
        return self


def _build_waymo_utils_stubs(model_path, datadir, colmap_calls):
    np_mod = types.ModuleType("numpy")
    np_mod.uint8 = int
    np_mod.int32 = int
    np_mod.float32 = float
    np_mod.bool_ = bool
    np_mod.eye = lambda n: _FakeArray(
        [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    )
    np_mod.zeros = lambda shape, dtype=None: _FakeArray(
        [[0] * shape[1] for _ in range(shape[0])]
    )
    np_mod.ones_like = lambda x: _FakeArray([[1.0]])
    np_mod.stack = lambda xs, axis=0: _FakeArray(xs)
    np_mod.array = lambda x: _FakeArray(x)
    np_mod.concatenate = lambda xs, axis=0: _FakeArray(xs)
    np_mod.logical_or = lambda a, b: a

    cv2_mod = types.ModuleType("cv2")
    torch_mod = types.ModuleType("torch")
    o3d_mod = types.ModuleType("open3d")

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda it, **kw: it

    cfg_mod = types.ModuleType("lib.config")
    cfg_mod.cfg = types.SimpleNamespace(
        model_path=model_path,
        source_path=datadir,
        data={},
    )

    box_mod = types.ModuleType("lib.utils.box_utils")
    box_mod.bbox_to_corner3d = lambda b: _FakeArray([[0.0, 0.0, 0.0]])
    box_mod.inbbox_points = lambda *a: None
    box_mod.get_bound_2d_mask = lambda **kw: _FakeArray([[0]])

    colmap_utils_mod = types.ModuleType("lib.utils.colmap_utils")
    colmap_utils_mod.read_points3D_binary = lambda *a: None
    colmap_utils_mod.read_extrinsics_binary = lambda *a: None
    colmap_utils_mod.qvec2rotmat = lambda *a: None

    data_utils_mod = types.ModuleType("lib.utils.data_utils")
    data_utils_mod.get_val_frames = lambda n, **kw: ([0], [])

    gfx_mod = types.ModuleType("lib.utils.graphics_utils")
    gfx_mod.get_rays = lambda *a: None
    gfx_mod.sphere_intersection = lambda *a: None

    gen_mod = types.ModuleType("lib.utils.general_utils")
    gen_mod.matrix_to_quaternion = lambda *a: None
    gen_mod.quaternion_to_matrix_numpy = lambda *a: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    readers_mod = types.ModuleType("lib.datasets.base_readers")
    readers_mod.storePly = lambda *a: None
    readers_mod.get_Sphere_Norm = lambda *a: {"center": [0, 0, 0], "radius": 1.0}

    colmap_waymo_mod = types.ModuleType("script.waymo.colmap_waymo_full")
    colmap_waymo_mod.run_colmap_waymo = lambda res: colmap_calls.append(res)

    return {
        "numpy": np_mod,
        "cv2": cv2_mod,
        "torch": torch_mod,
        "open3d": o3d_mod,
        "tqdm": tqdm_mod,
        "lib.config": cfg_mod,
        "lib.utils.box_utils": box_mod,
        "lib.utils.colmap_utils": colmap_utils_mod,
        "lib.utils.data_utils": data_utils_mod,
        "lib.utils.graphics_utils": gfx_mod,
        "lib.utils.general_utils": gen_mod,
        "lib.datasets.base_readers": readers_mod,
        "script.waymo.colmap_waymo_full": colmap_waymo_mod,
    }


def test_generate_dataparser_outputs_skips_colmap_when_not_building_pcd(tmp_path):
    datadir = tmp_path / "waymo_scene"
    img_dir = datadir / "images"
    img_dir.mkdir(parents=True)
    for cam in range(5):
        (img_dir / f"000000_{cam}.png").write_bytes(b"")
    (datadir / "timestamps.json").write_text(
        json.dumps(
            {
                "FRAME": {"000000": 0.0},
                "FRONT": {"000000": 0.0},
                "FRONT_LEFT": {"000000": 0.0},
                "FRONT_RIGHT": {"000000": 0.0},
                "SIDE_LEFT": {"000000": 0.0},
                "SIDE_RIGHT": {"000000": 0.0},
            }
        )
    )
    model_path = tmp_path / "model"
    model_path.mkdir()

    colmap_calls = []
    stubs = _build_waymo_utils_stubs(str(model_path), str(datadir), colmap_calls)
    fake_pose = _FakeArray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    fake_cam_info = (
        [fake_pose] * 5,
        [fake_pose] * 5,
        _FakeArray([fake_pose]),
        _FakeArray([[fake_pose]] * 5),
    )

    with patch.dict(sys.modules, stubs):
        sys.modules.pop("lib.utils.waymo_utils", None)
        waymo_utils = importlib.import_module("lib.utils.waymo_utils")
        with (
            patch.object(waymo_utils, "load_camera_info", return_value=fake_cam_info),
            patch.object(
                waymo_utils,
                "get_obj_pose_tracking",
                return_value=(_FakeArray([[[-1.0]]]), _FakeArray([[[-1.0]]]), {}),
            ),
        ):
            waymo_utils.generate_dataparser_outputs(
                datadir=str(datadir),
                selected_frames=[0, 0],
                build_pointcloud=False,
                cameras=[0],
            )

    assert colmap_calls == []


def test_run_colmap_waymo_raises_runtime_error_when_colmap_missing(tmp_path):
    datadir = tmp_path / "data"
    mask_dir = datadir / "dynamic_mask"
    mask_dir.mkdir(parents=True)
    (mask_dir / "000000_0.png").write_bytes(b"")
    img_dir = datadir / "images"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "000000_0.png"
    img_file.write_bytes(b"")
    model_path = tmp_path / "out"
    model_path.mkdir()

    np_mod = types.ModuleType("numpy")
    np_mod.uint8 = int
    cv2_mod = types.ModuleType("cv2")
    cv2_mod.imread = lambda p: _FakeArray([[0, 0]])
    cv2_mod.imwrite = lambda p, img: None
    scipy_mod = types.ModuleType("scipy")
    scipy_spatial_mod = types.ModuleType("scipy.spatial")
    scipy_rot_mod = types.ModuleType("scipy.spatial.transform")
    scipy_rot_mod.Rotation = object

    cfg_mod = types.ModuleType("lib.config")
    cfg_mod.cfg = types.SimpleNamespace(
        model_path=str(model_path),
        source_path=str(datadir),
        data={"split_test": -1, "split_train": -1, "use_colmap_pose": False},
    )
    waymo_utils_mod = types.ModuleType("lib.utils.waymo_utils")
    waymo_utils_mod.load_camera_info = lambda p: (None, [], None, None)
    data_utils_mod = types.ModuleType("lib.utils.data_utils")
    data_utils_mod.get_val_frames = lambda n, **kw: ([0], [])
    colmap_utils_mod = types.ModuleType("lib.utils.colmap_utils")
    colmap_utils_mod.read_extrinsics_binary = lambda *a: None
    colmap_utils_mod.qvec2rotmat = lambda *a: None

    stubs = {
        "numpy": np_mod,
        "cv2": cv2_mod,
        "scipy": scipy_mod,
        "scipy.spatial": scipy_spatial_mod,
        "scipy.spatial.transform": scipy_rot_mod,
        "lib.config": cfg_mod,
        "lib.utils.waymo_utils": waymo_utils_mod,
        "lib.utils.data_utils": data_utils_mod,
        "lib.utils.colmap_utils": colmap_utils_mod,
    }

    result = {
        "cams": [0],
        "image_filenames": [str(img_file)],
        "c2ws": [None],
        "ixts": [None],
        "frames_idx": [0],
    }

    with patch.dict(sys.modules, stubs):
        sys.modules.pop("script.waymo.colmap_waymo_full", None)
        colmap_mod = importlib.import_module("script.waymo.colmap_waymo_full")
        with patch.object(os, "system", return_value=32512):
            try:
                colmap_mod.run_colmap_waymo(result)
            except RuntimeError as exc:
                assert "COLMAP" in str(exc) or "colmap" in str(exc).lower()
            else:
                raise AssertionError("Expected RuntimeError when colmap fails")
