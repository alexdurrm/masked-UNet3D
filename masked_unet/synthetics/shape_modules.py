from abc import ABC
from math import ceil

import torch

# internal
from masked_unet.synthetics.shape_functions import draw_nd_ellipsoid, draw_nd_cuboid, draw_nd_pill, draw_3Dspiral
from masked_unet.utils.io_utils import save_tif

BORDER = 1
MASK_VAL = 1
BG_VAL = 0


############################################################################################
#
#                                           BASE SYNTHETIC
#
############################################################################################


class AbstractShape(ABC):
    def __init__(self, canvas_shape, bg_label=BG_VAL):
        self.canvas = torch.full(canvas_shape, fill_value=bg_label, dtype=torch.int)

    def __str__(self):
        return "{}".format(self.__class__.__name__)

    def save(self, output_path):
        save_tif(self.canvas, output_path)

    def get_values(self):
        return self.canvas.clone()

    def get_info(self):
        raise NotImplementedError


############################################################################################
#
#                                           ELLIPSOID
#
############################################################################################


class Ellipsoid(AbstractShape):
    def __init__(self, a: float, b: float, c: float,
                 param_type: str = "parametric",
                 mask_label: int = MASK_VAL,
                 bg_label: int = BG_VAL,
                 pad: int = BORDER):
        # Find radii given parametric definition
        if param_type == "parametric":
            self.radii = torch.Tensor([a, b, c])
        elif param_type == "shape":
            self.radii = torch.Tensor([(p - 2 * pad) / 2 - 0.5 for p in [a, b, c]])
        elif param_type == "geometric":
            elongation, flatness, volume = a, b, c
            a = ((elongation ** 2 * 3 * flatness * volume) / (4 * torch.pi)) ** (1 / 3)
            b = a / elongation
            c = a / (elongation * flatness)
            self.radii = torch.Tensor([round(a, 6), round(b, 6), round(c, 6)])
        else:
            raise NotImplementedError(f"{param_type} not implemented for {self.__class__.__name__}")
        assert all(r > 0 for r in self.radii), f"Invalid radii {self.radii}"
        canvas_shape = torch.ceil(2 * (self.radii + pad)).int().tolist()
        self.param_type = param_type
        # create ellipsoid
        super().__init__(canvas_shape=canvas_shape, bg_label=bg_label)
        ellipsoid_mask = draw_nd_ellipsoid(self.canvas.shape, radii=self.radii, discrete=True)
        self.canvas[ellipsoid_mask] = mask_label

    def __str__(self):
        return "{}_{}".format(self.__class__.__name__, self.param_type.upper()[:3])

    def get_th_elongation(self):
        return (max(self.radii) / torch.median(self.radii)).item()

    def get_th_flatness(self):
        return (torch.median(self.radii).item() / min(self.radii)).item()

    def get_th_volume(self):
        return (torch.pi * torch.prod(self.radii) * 4 / 3).item()

    def get_info(self):
        info = {f"radius_{i}": v.item() for i, v in enumerate(self.radii)}
        info["th_elongation"] = self.get_th_elongation()
        info["th_flatness"] = self.get_th_flatness()
        info["th_volume"] = self.get_th_volume()
        return info


############################################################################################
#
#                                           CUBOID
#
############################################################################################


class Cuboid(AbstractShape):
    def __init__(self, a: float, b: float, c: float,
                 param_type: str = "parametric",
                 mask_label: int = MASK_VAL,
                 bg_label: int = BG_VAL,
                 pad: int = BORDER):
        # 1. Find axes given specific parameterization
        if param_type == "parametric":
            self.axes = torch.Tensor([a, b, c])
        elif param_type == "shape":
            self.axes = torch.Tensor([(p - 2 * pad) for p in [a, b, c]])
        elif param_type == "common":
            self.axes = torch.Tensor([2 * p for p in [a, b, c]])
        elif param_type == "geometric":
            elongation, flatness, volume = a, b, c
            a = (flatness * volume * elongation ** 2) ** (1 / 3)
            b = a / elongation
            c = b / flatness
            self.axes = torch.Tensor([round(a), round(b), round(c)])
        else:
            raise NotImplementedError(f"{param_type} not implemented for {self.__class__.__name__}")
        assert all(r > 0 for r in self.axes), f"Invalid axes {self.axes}"
        canvas_shape = torch.ceil(2 * pad + self.axes).int().tolist()
        self.param_type = param_type
        # 2. create cuboid
        super().__init__(canvas_shape, bg_label=bg_label)
        cuboid_mask = draw_nd_cuboid(output_shape=self.canvas.shape, cuboid_axes=self.axes, discrete=True)
        self.canvas[cuboid_mask] = mask_label

    def __str__(self):
        return "{}_{}".format(self.__class__.__name__, self.param_type.upper()[:3])

    def get_th_volume(self):
        return (torch.prod(self.axes)).item()

    def get_th_elongation(self):
        return (max(self.axes) / torch.median(self.axes)).item()

    def get_th_flatness(self):
        return (torch.median(self.axes) / min(self.axes)).item()

    def get_info(self):
        info = {f"axes_{i}": v.item() for i, v in enumerate(self.axes)}
        info["th_elongation"] = self.get_th_elongation()
        info["th_flatness"] = self.get_th_flatness()
        info["th_volume"] = self.get_th_volume()
        return info


############################################################################################
#
#                                           RODS
#
############################################################################################

class Rod(AbstractShape):
    def __init__(self, a: float, b: float,
                 param_type: str = "parametric",
                 mask_label: int = MASK_VAL,
                 bg_label: int = BG_VAL,
                 pad: int = BORDER):
        # 1. Find axes given specific parameterization
        if param_type == "parametric":
            self.length, self.radius = a, b
        elif param_type == "shape":
            self.length, self.radius = a - 2 * pad, b / 2 - 2 * pad
        elif param_type == "geometric":
            elongation, volume = a, b
            self.radius = (volume / (torch.pi * (4 / 3 + 2 * elongation - 2))) ** (1 / 3)
            self.length = 2 * self.radius * elongation
        else:
            raise NotImplementedError(f"{param_type} not implemented for {self.__class__.__name__}")
        assert self.radius > 0, f"Invalid radius {self.radius}"
        assert self.length > 0, f"Invalid length {self.length}"
        canvas_shape = [ceil(2 * self.radius + 2 * pad), ceil(2 * self.radius + 2 * pad),
                        ceil(self.length + 2 * pad)]
        self.param_type = param_type
        # 2. create cuboid
        super().__init__(canvas_shape, bg_label=bg_label)
        pill_mask = draw_nd_pill(output_shape=self.canvas.shape, radius=self.radius, length=self.length)
        self.canvas[pill_mask] = mask_label

    def __str__(self):
        return "{}_{}".format(self.__class__.__name__, self.param_type.upper()[:3])

    def get_th_volume(self):
        small_length = self.length - 2 * self.radius
        return 4 / 3 * torch.pi * (self.radius ** 3) + (torch.pi * small_length * (self.radius ** 2))

    def get_th_elongation(self):
        return self.length / (2 * self.radius)

    def get_info(self):
        info = {"length": self.length, "radius": self.radius,
                "th_elongation": self.get_th_elongation(),
                "th_volume": self.get_th_volume()}
        return info


############################################################################################
#
#                                           SPIRAL
#
############################################################################################

class Spiral(AbstractShape):
    def __init__(self, a, b, c, param_type="parametric", mask_label=MASK_VAL, bg_label=BG_VAL, pad=BORDER):
        # select right parameters for given parameterization
        if param_type == "parametric":
            base, height, radius = a, b, c
        else:
            raise NotImplementedError(f"{param_type} not implemented for {self.__class__.__name__}")
        self.base, self.height, self.radius = base, height, radius
        assert self.base > 0, f"Invalid base {self.base}"
        assert self.height > 0, f"Invalid height {self.height}"
        assert self.radius > 0, f"Invalid radius {self.radius}"
        # 2. initialize parent
        canvas_shape = [self.base + 2 * pad, self.base + 2 * pad, self.height + 2 * pad]
        super().__init__(canvas_shape=canvas_shape, bg_label=bg_label)
        # 3. draw prism
        self.canvas = draw_3Dspiral(self.canvas.shape, base=self.base, height=self.height, radius=self.radius,
                                    n_cycles=1)

    def get_info(self):
        info = {"base": self.base, "height": self.height, "radius": self.radius}
        return info


SYNTHETIC_SHAPES = {"Ellipsoid": Ellipsoid, "Cuboid": Cuboid, "Rod": Rod, "Spiral": Spiral}