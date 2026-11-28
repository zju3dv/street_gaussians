import importlib
import sys
import types
from unittest.mock import patch


class _FakeTensor:
    def __init__(self, shape):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)

    @property
    def values(self):
        return _FakeTensor(self.shape[:-1] if len(self.shape) > 1 else self.shape)

    def _numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def squeeze(self, dim=None):
        if dim is None:
            new_shape = tuple(d for d in self.shape if d != 1)
            return _FakeTensor(new_shape)
        if dim < 0:
            dim += len(self.shape)
        if self.shape[dim] == 1:
            new_shape = self.shape[:dim] + self.shape[dim + 1 :]
            return _FakeTensor(new_shape)
        return _FakeTensor(self.shape)

    def unsqueeze(self, dim):
        if dim < 0:
            dim += len(self.shape) + 1
        new_shape = self.shape[:dim] + (1,) + self.shape[dim:]
        return _FakeTensor(new_shape)

    def expand(self, *sizes):
        new_shape = []
        offset = len(sizes) - len(self.shape)
        for idx, size in enumerate(sizes):
            if size == -1:
                new_shape.append(self.shape[idx - offset])
            else:
                new_shape.append(size)
        return _FakeTensor(tuple(new_shape))

    def view(self, *shape):
        numel = self._numel()
        if -1 in shape:
            if numel == 0:
                raise RuntimeError(
                    f"cannot reshape tensor of 0 elements into shape {list(shape)} "
                    "because the unspecified dimension size -1 can be any value "
                    "and is ambiguous"
                )
            known = 1
            for s in shape:
                if s != -1:
                    known *= s
            shape = tuple(numel // known if s == -1 else s for s in shape)
        return _FakeTensor(shape)

    def max(self, dim=None):
        return self

    def isnan(self):
        return _FakeTensor(self.shape)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            new_shape = []
            dim_idx = 0
            for sub in item:
                if sub is None:
                    new_shape.append(1)
                elif isinstance(sub, slice):
                    start, stop, step = sub.indices(self.shape[dim_idx])
                    new_shape.append(len(range(start, stop, step)))
                    dim_idx += 1
            new_shape.extend(self.shape[dim_idx:])
            return _FakeTensor(tuple(new_shape))
        return _FakeTensor(self.shape)

    def __setitem__(self, key, value):
        return None

    def __truediv__(self, other):
        return _FakeTensor(self.shape)

    def __lt__(self, other):
        return _FakeTensor(self.shape)

    def __gt__(self, other):
        return _FakeTensor(self.shape)

    def __ge__(self, other):
        return _FakeTensor(self.shape)

    def __le__(self, other):
        return _FakeTensor(self.shape)

    def __add__(self, other):
        return _FakeTensor(self.shape)


def _build_fake_modules():
    torch_mod = types.ModuleType("torch")
    torch_mod.nn = types.ModuleType("torch.nn")
    torch_mod.nn.Module = object
    torch_mod.cuda = types.SimpleNamespace(empty_cache=lambda: None)
    torch_mod.zeros = lambda shape, **kwargs: _FakeTensor(shape)
    torch_mod.zeros_like = lambda t: _FakeTensor(t.shape)
    torch_mod.normal = lambda mean, std: _FakeTensor(mean.shape)
    torch_mod.matmul = lambda a, b: _FakeTensor(a.shape[:-1] + (b.shape[-1],))
    torch_mod.all = lambda t, dim=-1: _FakeTensor(t.shape[:dim])
    torch_mod.logical_and = lambda a, b: _FakeTensor(a.shape)
    torch_mod.logical_or = lambda a, b: _FakeTensor(a.shape)
    torch_mod.logical_not = lambda a: _FakeTensor(a.shape)

    np_mod = types.ModuleType("numpy")
    np_mod.float32 = float

    cfg_mod = types.ModuleType("lib.config")
    cfg_mod.cfg = types.SimpleNamespace(optim={})

    class _BaseGaussianModel:
        pass

    gm_mod = types.ModuleType("lib.models.gaussian_model")
    gm_mod.GaussianModel = _BaseGaussianModel

    gen_mod = types.ModuleType("lib.utils.general_utils")
    gen_mod.quaternion_to_matrix = lambda q: _FakeTensor((q.shape[0], 3, 3))
    gen_mod.inverse_sigmoid = lambda x: x
    gen_mod.matrix_to_quaternion = lambda m: m
    gen_mod.get_expon_lr_func = lambda **kw: None
    gen_mod.quaternion_raw_multiply = lambda a, b: a

    sh_mod = types.ModuleType("lib.utils.sh_utils")
    sh_mod.RGB2SH = lambda x: x
    sh_mod.IDFT = lambda *a: None

    readers_mod = types.ModuleType("lib.datasets.base_readers")
    readers_mod.fetchPly = lambda p: None

    ply_mod = types.ModuleType("plyfile")
    ply_mod.PlyData = object
    ply_mod.PlyElement = object

    simple_knn_mod = types.ModuleType("simple_knn")
    simple_knn_c_mod = types.ModuleType("simple_knn._C")
    simple_knn_c_mod.distCUDA2 = lambda x: x

    return {
        "torch": torch_mod,
        "torch.nn": torch_mod.nn,
        "numpy": np_mod,
        "lib.config": cfg_mod,
        "lib.models.gaussian_model": gm_mod,
        "lib.utils.general_utils": gen_mod,
        "lib.utils.sh_utils": sh_mod,
        "lib.datasets.base_readers": readers_mod,
        "plyfile": ply_mod,
        "simple_knn": simple_knn_mod,
        "simple_knn._C": simple_knn_c_mod,
    }


def test_densify_and_prune_with_zero_gaussians():
    fake_modules = _build_fake_modules()
    with patch.dict(sys.modules, fake_modules):
        sys.modules.pop("lib.models.gaussian_model_actor", None)
        actor_mod = importlib.import_module("lib.models.gaussian_model_actor")
        GaussianModelActor = actor_mod.GaussianModelActor

        actor = GaussianModelActor.__new__(GaussianModelActor)
        actor.random_initialization = True
        actor.deformable = False
        actor.extent = 1.0
        actor.percent_big_ws = 0.1
        actor.min_xyz = _FakeTensor((3,))
        actor.max_xyz = _FakeTensor((3,))
        actor.xyz_gradient_accum = _FakeTensor((0, 2))
        actor.denom = _FakeTensor((0, 1))
        actor.get_xyz = _FakeTensor((0, 3))
        actor.get_opacity = _FakeTensor((0, 1))
        actor.get_scaling = _FakeTensor((0, 3))
        actor.get_rotation = _FakeTensor((0, 4))
        actor.scalar_dict = {}
        actor.tensor_dict = {}
        actor.densify_and_clone = lambda grads, max_grad, extent: None
        actor.densify_and_split = lambda grads, max_grad, extent: None
        actor.prune_points = lambda mask: None

        scalars, tensors = actor.densify_and_prune(
            max_grad=0.0002,
            min_opacity=0.005,
            prune_big_points=True,
        )
        assert scalars == {}
        assert tensors == {}


def test_densify_and_prune_with_single_gaussian_keeps_1d_mask():
    fake_modules = _build_fake_modules()
    seen_masks = []
    with patch.dict(sys.modules, fake_modules):
        sys.modules.pop("lib.models.gaussian_model_actor", None)
        actor_mod = importlib.import_module("lib.models.gaussian_model_actor")
        GaussianModelActor = actor_mod.GaussianModelActor

        actor = GaussianModelActor.__new__(GaussianModelActor)
        actor.random_initialization = True
        actor.deformable = False
        actor.extent = 1.0
        actor.percent_big_ws = 0.1
        actor.min_xyz = _FakeTensor((3,))
        actor.max_xyz = _FakeTensor((3,))
        actor.xyz_gradient_accum = _FakeTensor((1, 2))
        actor.denom = _FakeTensor((1, 1))
        actor.get_xyz = _FakeTensor((1, 3))
        actor.get_opacity = _FakeTensor((1, 1))
        actor.get_scaling = _FakeTensor((1, 3))
        actor.get_rotation = _FakeTensor((1, 4))
        actor.scalar_dict = {}
        actor.tensor_dict = {}
        actor.densify_and_clone = lambda grads, max_grad, extent: None
        actor.densify_and_split = lambda grads, max_grad, extent: None
        actor.prune_points = lambda mask: seen_masks.append(mask.shape)

        actor.densify_and_prune(
            max_grad=0.0002,
            min_opacity=0.005,
            prune_big_points=True,
        )
        assert seen_masks == [(1,)]
