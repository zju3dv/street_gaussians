import importlib
import sys
import types
from unittest.mock import patch


def _build_fake_modules():
    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(empty_cache=lambda: None)
    torch_mod.utils = types.ModuleType("torch.utils")
    torch_mod.utils.tensorboard = types.ModuleType("torch.utils.tensorboard")
    torch_mod.utils.tensorboard.SummaryWriter = object

    def _empty_stub(name):
        mod = types.ModuleType(name)
        for attr in (
            "l1_loss",
            "l2_loss",
            "psnr",
            "ssim",
            "save_img_torch",
            "visualize_depth_numpy",
            "StreetGaussianRenderer",
            "StreetGaussianModel",
            "safe_state",
            "Camera",
            "save_cfg",
            "Scene",
            "Dataset",
            "searchForMaxIteration",
        ):
            setattr(mod, attr, object)
        return mod

    cfg_mod = types.ModuleType("lib.config")
    cfg_mod.cfg = types.SimpleNamespace()

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda *a, **kw: None

    class _FakeTensor:
        def __init__(self, shape=(1, 4, 4)):
            self.shape = shape

        def to(self, *a, **kw):
            return self

        def bool(self):
            return self

        def mean(self):
            return self

        def double(self):
            return 0.0

        def __getitem__(self, item):
            return self

    torch_mod.clamp = lambda t, *a, **kw: t
    torch_mod.ones_like = lambda t: _FakeTensor(t.shape)

    def _stub_fn(*a, **kw):
        return _FakeTensor()

    mods = {
        "torch": torch_mod,
        "torch.utils": torch_mod.utils,
        "torch.utils.tensorboard": torch_mod.utils.tensorboard,
        "lib.utils.loss_utils": _empty_stub("lib.utils.loss_utils"),
        "lib.utils.img_utils": _empty_stub("lib.utils.img_utils"),
        "lib.models.street_gaussian_renderer": _empty_stub(
            "lib.models.street_gaussian_renderer"
        ),
        "lib.models.street_gaussian_model": _empty_stub(
            "lib.models.street_gaussian_model"
        ),
        "lib.utils.general_utils": _empty_stub("lib.utils.general_utils"),
        "lib.utils.camera_utils": _empty_stub("lib.utils.camera_utils"),
        "lib.utils.cfg_utils": _empty_stub("lib.utils.cfg_utils"),
        "lib.models.scene": _empty_stub("lib.models.scene"),
        "lib.datasets.dataset": _empty_stub("lib.datasets.dataset"),
        "lib.config": cfg_mod,
        "lib.utils.system_utils": _empty_stub("lib.utils.system_utils"),
        "tqdm": tqdm_mod,
    }
    mods["lib.utils.loss_utils"].l1_loss = _stub_fn
    mods["lib.utils.loss_utils"].psnr = _stub_fn
    return mods


def test_training_report_survives_tensorboard_histogram_typeerror():
    fake_modules = _build_fake_modules()
    scalars_logged = []

    class _FakeWriter:
        def add_scalar(self, tag, val, step):
            scalars_logged.append((tag, val, step))

        def add_images(self, *a, **kw):
            return None

        def add_histogram(self, tag, values, step):
            raise TypeError(
                "No loop matching the specified signature and casting "
                "was found for ufunc greater"
            )

    class _FakeImage:
        shape = (3, 4, 4)

        def to(self, *a, **kw):
            return self

        def __getitem__(self, item):
            return self

    fake_cam = types.SimpleNamespace(
        image_name="cam0",
        original_image=_FakeImage(),
    )
    fake_gaussians = types.SimpleNamespace(
        get_opacity=[0.1, 0.5],
        get_xyz=types.SimpleNamespace(shape=(2, 3)),
    )
    fake_scene = types.SimpleNamespace(
        gaussians=fake_gaussians,
        getTestCameras=lambda: [],
        getTrainCameras=lambda: [fake_cam],
    )
    fake_renderer = types.SimpleNamespace(
        render=lambda viewpoint, gaussians: {"rgb": fake_cam.original_image}
    )

    with patch.dict(sys.modules, fake_modules):
        sys.modules.pop("train", None)
        train_mod = importlib.import_module("train")
        tb_writer = _FakeWriter()
        train_mod.training_report(
            tb_writer=tb_writer,
            iteration=7000,
            scalar_stats={},
            tensor_stats={},
            testing_iterations=[7000, 30000],
            scene=fake_scene,
            renderer=fake_renderer,
        )

    assert ("test/points_total", 2, 7000) in scalars_logged
