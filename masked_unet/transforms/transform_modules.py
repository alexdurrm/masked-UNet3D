from random import shuffle

from scipy.spatial.transform import Rotation as R
from torch.nn import Module

# internal
from masked_unet.transforms.transform_functions import *
from masked_unet.utils.iter_utils import get_random_subset


###############################################################################
#
#                           CROPPING AND PADDING
#
###############################################################################


class ROICropper(Module):
    """ Crop the region of interest by removing as much background label as possible """
    def __init__(self, bg_label, dims: [int | list | tuple | torch.Tensor] = None, **kwargs):
        super().__init__(**kwargs)
        self.bg_label = bg_label
        self.dims = dims

    def set_params(self, bg_label, dims):
        self.bg_label = bg_label
        self.dims = dims

    def get_params(self) -> dict:
        return {"bg_label": self.bg_label,
                "dims": self.dims}

    def forward(self, *tensors):
        out = [crop_nd_roi(t, bg_label=self.bg_label, dims=self.dims) for t in tensors]
        if len(out) == 1:
            return out[0]
        else:
            return out


class MyPadding(Module):
    """ Pad the given input """
    def __init__(self, pad, mode="constant", pad_label=0, **kwargs):
        super().__init__(**kwargs)
        self.pad = pad
        self.mode = mode
        self.pad_label = pad_label

    def set_params(self, pad, mode, pad_label):
        self.pad = pad
        self.mode = mode
        self.pad_label = pad_label

    def get_params(self) -> dict:
        return {"pad": self.pad, "mode": self.mode, "pad_label": self.pad_label}

    def forward(self, *tensors):
        out = [torch.nn.functional.pad(t, self.pad, self.mode, value=self.pad_label) for t in tensors]
        if len(out) == 1:
            return out[0]
        else:
            return out


class RandomPadding(MyPadding):
    """ Randomly pad the given inputs """
    def __init__(self, min_pad, max_pad, pad_label=0, dims=3, **kwargs):
        self.min_pad = min_pad
        self.max_pad = max_pad
        self.dims = dims
        pads = tuple(torch.randint(low=min_pad, high=max_pad, size=(2 * self.dims,)).tolist())
        super().__init__(pad=pads, pad_label=pad_label, **kwargs)

    def forward(self, *tensors, update_params=True):
        if update_params:
            self.pad = tuple(torch.randint(low=self.min_pad, high=self.max_pad, size=(2 * self.dims,)).tolist())
        return super().forward(*tensors)


class LabelSwap(Module):
    """ Swap the two labels """
    def __init__(self, label1, label2, **kwargs):
        self.label1, self.label2 = label1, label2
        super().__init__(**kwargs)

    def forward(self, *tensors):
        out = []
        for x in tensors:
            out.append(swap_labels(x, self.label1, self.label2))
        if len(out) == 1:
            return out[0]
        else:
            return out


class RandomLabelSwap(LabelSwap):
    """ Randomly swap the two labels with a given probability """
    def __init__(self, label1, label2, p_swap=0.5, **kwargs):
        self.p_swap = p_swap
        self._do_swap = torch.rand(1) > self.p_swap
        super().__init__(label1=label1, label2=label2, **kwargs)

    def forward(self, *tensors, update_params=True):
        if update_params:
            self._do_swap = torch.rand(1) > self.p_swap
        if self._do_swap:
            return super().forward(*tensors)
        else:
            if len(tensors) > 1:
                return tensors
            else:
                return tensors[0]


###############################################################################
#
#                           AFFINE TRANSFORMATIONS
#
###############################################################################


class AffineTransform3D(Module):
    """ Module to apply a 3D Affine operation on a tensor"""

    def __init__(self, op_mat=None, reshape=True, mode="nearest", requires_grad=False, device="cpu", **kwargs):
        super().__init__(**kwargs)
        self.requires_grad_(requires_grad=requires_grad)
        op_matrix = torch.FloatTensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) if op_mat is None else op_mat
        self.op_mat = torch.nn.Parameter(op_matrix.to(device), requires_grad=requires_grad)
        self.reshape = reshape
        self.mode = mode
        self.device = device

    def to(self, device, *args, **kwargs):
        super().to(device, *args, **kwargs)
        self.device = device

    def set_affine_mat(self, op_mat):
        self.op_mat.copy_(op_mat)

    def get_affine_mat(self):
        return self.op_mat.detach()

    def set_params(self, op_mat, reshape, mode):
        self.op_mat.copy_(op_mat)
        self.reshape = reshape
        self.mode = mode

    def get_params(self) -> dict:
        return {"op_mat": self.op_mat.detach(), "reshape": self.reshape, "mode": self.mode}

    def forward(self, *tensors, update_params=True):
        out = [apply_affine_matrix(t, self.op_mat, mode=self.mode, reshape=self.reshape) for t in tensors]
        if len(out) == 1:
            return out[0]
        else:
            return out


class Rotate3D(AffineTransform3D):
    """ Apply a rotation given a rotation information """

    def __init__(self, rotation, rotation_type, **kwargs):
        self.rotation = rotation
        self.rotation_type = rotation_type
        super().__init__(op_mat=self.get_affine_mat(), **kwargs)

    def get_affine_mat(self):
        if self.rotation_type == "euler":
            rotation = R.from_euler("xyz", self.rotation, degrees=True)
        elif self.rotation_type == "quat":
            rotation = R.from_quat(self.rotation)
        elif self.rotation_type == "matrix":
            rotation = R.from_matrix(self.rotation)
        elif self.rotation_type == "rotation":
            rotation = self.rotation
        else:
            raise ValueError(f"Unknown rotation type {self.rotation_type}")
        return torch.FloatTensor(rotation.as_matrix())

    def get_params(self):
        d = super().get_params()
        d.update({"rotation": self.rotation, "rotation_type": self.rotation_type})
        return d

    def set_params(self, rotation, rotation_type, **kwargs):
        self.rotation = rotation
        self.rotation_type = rotation_type
        super().set_params(op_mat=self.get_affine_mat(), **kwargs)


class Random3DRotation(Rotate3D):
    """ Apply random Rotations on 3D tensors """

    def __init__(self, **kwargs):
        super().__init__(rotation=R.random(), rotation_type="rotation", **kwargs)

    def forward(self, *tensors, update_params=True):
        if update_params:
            self.rotation = R.random()
            super().set_affine_mat(super().get_affine_mat())
        return super().forward(*tensors)


class Flip(AffineTransform3D):
    # Find a way to integrate a subtype of flip into Affine transforms, obviously not as flexible as FLip
    def __init__(self, flip_dims: [int | list | tuple], **kwargs):
        self.flip_dims = [flip_dims] if isinstance(flip_dims, int) else flip_dims
        super().__init__(op_mat=self.get_affine_mat(), **kwargs)

    def get_affine_mat(self):
        diag = torch.zeros(3, 3).fill_diagonal_(1)
        for dim in self.flip_dims:
            diag[dim, dim] = -1
        return diag

    def get_params(self) -> dict:
        return {"flip_dims": self.flip_dims}

    def set_params(self, flip_dims, **kwargs):
        self.flip_dims = [flip_dims] if isinstance(flip_dims, int) else flip_dims
        kwargs["reshape"] = kwargs.get("reshape", False)
        kwargs["mode"] = kwargs.get("mode", "nearest")
        super().set_params(op_mat=self.get_affine_mat(), **kwargs)

    def __str__(self):
        return "OP: {} dims: {}".format(self.__class__.__name__, self.flip_dims)

    def forward(self, *tensors):
        if len(self.flip_dims) == 0:
            return tensors
        out = [torch.flip(t, dims=self.flip_dims) for t in tensors]
        if len(out) == 1:
            return out[0]
        else:
            return out


class RandomFlip(Flip):
    """ Apply random Flipping Transformations on ND tensors """

    def __init__(self, dims: [tuple | list | int]):
        self.dimensions = [dims] if isinstance(dims, int) else dims
        super().__init__(flip_dims=get_random_subset(self.dimensions))

    def forward(self, *tensors, update_params: bool = True):
        if update_params:
            self.set_params(flip_dims=get_random_subset(self.dimensions))
        return super().forward(*tensors)


class Rescale3D(AffineTransform3D):
    """ Apply random Scaling Transformation on 3D tensors """

    def __init__(self, scale, *args, **kwargs):
        self.scale = scale
        super().__init__(op_mat=self.get_affine_mat(), *args, **kwargs)

    def get_affine_mat(self):
        return self.scale * torch.FloatTensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def set_scaling(self, scale):
        self.scale = scale
        super().set_affine_mat(self.get_affine_mat())


class RescaleToTargetVolume3D(Module):
    """ Apply random Scaling Transformation on 3D tensors """

    def __init__(self, target_volume, std_volume=0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scaler = Rescale3D(1.0)
        self.target_vol = target_volume
        self.std_volume = std_volume

    def rescale(self, tensor):
        # get non zero volume
        vol_input = tensor.ne(0).sum()
        # set scaling factor
        scale_factor = (self.target_vol / vol_input) ** (1 / 3)
        if self.std_volume != 0:
            scale_factor = torch.normal(scale_factor, std=self.std_volume)[0]
        self.scaler.set_scaling(scale_factor)
        # apply padding to avoid cropping object
        pad_val = max(0, int(1 / scale_factor))
        padded_t = torch.nn.functional.pad(tensor, (pad_val,) * 6, mode="constant", value=0)
        # perform rescale
        rescaled = self.scaler(padded_t)
        return rescaled

    def forward(self, *tensors):
        out = [self.rescale(t) for t in tensors]
        if len(out) == 1:
            return out[0]
        else:
            return out


class Random3DScaling(Rescale3D):
    """ Apply random Scaling Transformation on 3D tensors """

    def __init__(self, min_scale, max_scale, **kwargs):
        super().__init__(scale=min_scale, **kwargs)
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.scale = torch.rand(1, device=self.device) * (self.max_scale - self.min_scale) + self.min_scale
        self.identity = torch.FloatTensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def to(self, device, *args, **kwargs):
        super().to(device, *args, **kwargs)
        self.identity = self.identity.to(device)

    def forward(self, *tensors, update_params=True):
        if update_params:
            self.scale = torch.rand(1, device=self.device) * (self.max_scale - self.min_scale) + self.min_scale
            self.set_affine_mat(self.identity * self.scale)
        return super().forward(*tensors)


class RandomDimensionSwap(Module):
    """ Randomly swap given dimensions """

    def __init__(self, dims: [tuple | list | int], **kwargs):
        self.dims = [dims] if isinstance(dims, int) else dims
        super().__init__(**kwargs)

    def set_params(self, dims):
        self.dims = [dims] if isinstance(dims, int) else dims

    def get_params(self) -> dict:
        return {"dims": self.dims}

    def forward(self, *tensors, update_params=True):
        if update_params:
            shuffle(self.dims)
        out = [swap_dims(t, dims_to_modify=self.dims) for t in tensors]
        if len(out) == 1:
            return out[0]
        else:
            return out


TRANSFORMS = {
    "roicropper": ROICropper,
    "mypadding": MyPadding,
    "randompadding": RandomPadding,
    "affinetransform3d": AffineTransform3D,
    "rotate3d": Rotate3D,
    "random3drotation": Random3DRotation,
    "flip": Flip,
    "randomflip": RandomFlip,
    "rescale3d": Rescale3D,
    "random3dscaling": Random3DScaling,
    "randomdimensionswap": RandomDimensionSwap,
}


def get_transform(config: dict):
    """
    General function to retrieve a transform module
    Args:
        config: dict containing transform information
    Returns:
        transformation module
    """
    if config is None:
        return None
    cls = config.pop("cls").lower()
    transform = TRANSFORMS[cls](**config)
    return transform


def get_transforms(config: [dict | list]):
    """
    General function to retrieve multiple transform modules as a list
    Args:
        config: list of dict or dict containing metrics information
    Returns:
        a list of modules
    """
    if config is None:
        return None
    configs = config if isinstance(config, list) else [config]
    return [get_transform(conf) for conf in configs]
