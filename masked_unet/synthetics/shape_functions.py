import torch

# internal
from masked_unet.transforms.transform_functions import label_defragmentation
from masked_unet.utils.voxels_utils import get_nd_positions, get_eigenvec_from_pos


# ###################################################################
#
#                   SYNTHETIC CREATION UTILITIES
#
# ###################################################################


def get_centroid_from_mask(mask: torch.Tensor, positions: torch.Tensor = None) -> list:
    """
    Returns the position of the centroid of the mask
    Args:
        mask: torch.Tensor where values indicate the weight of the voxel
        positions: optional, the positions of each voxel, if mask is shape [A,B], positions is of shape [A,B,2]
    Returns:
        list indicating the position of the center of mass of the mask
    """
    if positions is None:
        positions = get_nd_positions(mask.shape)
    assert positions.shape[:-1] == mask.shape, "Expected positions to be coherent with mask shape"
    # perform a weighted mean of positions relative to mask values
    dim_to_reduce = tuple([i for i in range(mask.ndim)])
    weighted_pos = torch.sum(mask[..., None] * positions, dim=dim_to_reduce) / torch.sum(mask)  # [3]
    return weighted_pos.tolist()


def get_eigenvec_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """
    Compute the principal axes of the given mask
    Args:
        mask: torch.Tensor where 0 is ignores and the rest is taken into account
    Returns:
        a list of vectors indicating the principal components axes
    """
    mask_positions = torch.nonzero(mask)  # select positions where mask is non-zero
    return get_eigenvec_from_pos(mask_positions.float(), center=True, allow_symmetric=False)


####################################################################
#
#                       SYNTHETIC SHAPES UTILITIES
#
####################################################################
def draw_nd_pill(output_shape, radius, length, origin=None, coordinates="center") -> torch.Tensor:
    len_cylinder = length - 2 * radius
    center = [0] * len(output_shape) if origin is None else origin
    pos_sphere_left = [c for c in center]
    pos_sphere_right = [c for c in center]
    pos_sphere_left[-1] = center[-1] - len_cylinder / 2
    pos_sphere_right[-1] = center[-1] + len_cylinder / 2
    end_left = 2 * draw_nd_sphere(output_shape=output_shape, radius=radius,
                                  origin=pos_sphere_left, coordinates=coordinates)
    end_right = draw_nd_sphere(output_shape=output_shape, radius=radius,
                               origin=pos_sphere_right, coordinates=coordinates)
    output = torch.logical_or(end_left, end_right)
    if len_cylinder < 0:
        raise ValueError("Length must be at least twice value of the radius")
    cylinder = draw_nd_cylinder(output_shape=output_shape, radius=radius, length=len_cylinder,
                                origin=origin, coordinates=coordinates)
    output = torch.logical_or(output, cylinder)
    return output


def draw_nd_cylinder(output_shape, radius, length, origin=None, coordinates="center") -> torch.Tensor:
    positions = get_nd_positions(output_shape, origin=origin, coordinates=coordinates)
    bool_len = positions[..., -1].abs().le(length / 2)
    bool_radius = torch.linalg.vector_norm(positions[..., :-1], dim=-1).le(radius)
    return torch.logical_and(bool_len, bool_radius)


def draw_nd_sphere(output_shape: (tuple | list),
                   radius: float,
                   origin: (tuple | list) = None,
                   coordinates: str = "center",
                   discrete: bool = True,
                   positions: torch.Tensor = None) -> torch.Tensor:
    """
    Draws a sphere on a tensor of the specified shape.
    Args:
        output_shape: shape of the tensor on which to draw an ellipsoid
        radius: radius of the sphere
        origin: position at which the center of the sphere in the output tensor is located,
        coordinates: "center" or "corner", defines which grid we use
        discrete: if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: optional the position of each voxel
    Returns:
        tensor of the same shape as input tensor with a sphere drawn on it
    """
    return draw_nd_ellipsoid(output_shape=output_shape, radii=[radius] * len(output_shape), origin=origin,
                             coordinates=coordinates, discrete=discrete, positions=positions)


def draw_nd_ellipsoid(output_shape: (tuple | list),
                      radii: (list | tuple | torch.Tensor),
                      origin: (list | tuple) = None,
                      coordinates: str = "center",
                      discrete: bool = True,
                      positions: torch.Tensor = None) -> torch.Tensor:
    """
    Draws an ellipsoid with the given parameters on a tensor of the specified shape.
    When discrete: replace the original values, else: adds the new values to the originals.
    Args:
        output_shape: shape of the tensor on which to draw an ellipsoid
        radii: list or tuple of length D, giving ellipsoid radii
        origin: position at which the center of the ellipsoid is located
        coordinates: "center" or "corner", defines which grid we use
        discrete: if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: optional the position of each voxel
    Returns:
        tensor of the same shape as input tensor with an ellipsoid drawn on it
    """
    dim = len(output_shape)
    origin = [0] * dim if origin is None else origin
    if positions is None:
        positions = get_nd_positions(output_shape, origin=origin, coordinates=coordinates)  # (...,D)
    else:
        assert positions.shape[:-1] == output_shape, "Expected positions to have same shape as expected output"
        positions = positions - torch.Tensor(origin).view(*[1] * dim, dim)
    if discrete:
        radii = radii if isinstance(radii, torch.Tensor) else torch.Tensor(radii)
        assert len(radii) == dim, f"Expected as many radii as tensor dims"
        ell_coord = radii.view(*[1, ] * dim, dim)
        distances = torch.sum(positions ** 2 / ell_coord ** 2, dim=-1)
        output = torch.less_equal(distances, 1)
    else:
        raise NotImplementedError  # TODO: implement
    return output


def draw_nd_cuboid(output_shape: (tuple | list),
                   cuboid_axes: (tuple | list | torch.Tensor),
                   origin: (tuple | list) = None,
                   coordinates: str = "center",
                   discrete: bool = True,
                   positions: torch.Tensor = None) -> torch.Tensor:
    """
    Draws a cuboid with the given parameters on a tensor of the given shape.
    When discrete: replace the original values, else: adds the new values to the originals.
    Args:
        output_shape: shape of the tensor on which to draw a cuboid
        cuboid_axes: list of size (D,) giving cuboid axes length.
        origin: position at which the center of the cuboid is located
        coordinates: "center" or "corner", defines which grid we use
        discrete: (bool) if true set the cuboid borders as hard 0 or 1, else, soften them between (0,1)
        positions: optional the position of each voxel
    Returns:
        tensor of the same shape as input tensor with a cuboid drawn on it
    """
    # TODO: no need to go through positions, indexing should be enough
    cuboid_axes = cuboid_axes if isinstance(cuboid_axes, torch.Tensor) else torch.Tensor(cuboid_axes)
    dim = len(output_shape)
    assert len(cuboid_axes) == dim, "Expected cuboid to have as many dimensions as input tensor"
    if positions is None:
        positions = get_nd_positions(output_shape, origin=origin, coordinates=coordinates)  # (...,D)
    else:
        assert positions.shape[:-1] == output_shape, "Expected positions to have same shape as expected output"
        positions = positions - torch.Tensor(origin).view(*[-1] * dim, dim)
    if discrete:
        cub_coord = (cuboid_axes / 2).view(*[1, ] * dim, dim)  # .repeat(locations.shape)
        dist_to_param = cub_coord - positions.abs()
        output = torch.all(dist_to_param >= 0, dim=-1)  # true if positions in all dims are inside the cube
    else:
        # 1. border positions of the cuboid
        borders_cub = torch.stack([-cuboid_axes / 2, cuboid_axes / 2], dim=1)  # [Dim, 2]
        # 2. border positions of each pixel
        pxl_brdr = torch.stack([positions - 0.5, positions + 0.5], dim=-1)  # [...,Dim,2]
        # 3. clip intersection points to pixel borders
        min_border = torch.maximum(pxl_brdr[..., 0], torch.minimum(borders_cub[..., 0], pxl_brdr[..., 1]))  # [..., Dim]
        max_border = torch.maximum(pxl_brdr[..., 0], torch.minimum(borders_cub[..., 1], pxl_brdr[..., 1]))
        # 4. compute delta between internals
        delta = max_border - min_border
        # 5. compute volume
        volume = torch.prod(delta, dim=-1)
        # 6. fill where needed
        output = torch.zeros(output_shape)
        output[volume > 0] = volume
    return output


def draw_nd_split_volume(output_shape: (tuple | list),
                         normal: (tuple | list | torch.Tensor),
                         center: (tuple | list) = None,
                         coordinates: str = "center",
                         discrete: bool = True,
                         positions: torch.Tensor = None) -> torch.Tensor:
    """
    Gets a mask with a plane splitting it in two parts. 0 and 1 if discrete, else 0.0 to 1.0.
    Args:
        output_shape: shape of the tensor on which to fill with plane split
        center: position through which passes the plane
        coordinates: coordinates: "center" or "corner", defines which grid we use
        normal: normal vector of the plane indicating the direction of filling
        discrete: (bool) if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: optional the position of each voxel
    Returns:
        return a volume with values on one side of the plane
    """
    normal = normal if isinstance(normal, torch.Tensor) else torch.Tensor(normal)
    dim = len(output_shape)
    assert len(center) == len(normal) == dim, f"Expected coordinates to have {dim} dimensions"
    if positions is None:
        positions = get_nd_positions(output_shape, origin=center, coordinates=coordinates)  # (...,D)
    else:
        assert positions.shape[:-1] == output_shape, "Expected positions to have same shape as expected output"
        positions = positions - torch.Tensor(center).view(*[1] * dim, dim)
    dot_product = torch.tensordot(positions, normal, dims=1)  # (...)
    if discrete:
        filled_volume = dot_product >= 0
    else:
        raise NotImplementedError  # TODO: implement intensity split
    return filled_volume


def draw_3Dspiral(output_shape: (tuple | list), height, base, radius, n_cycles, sampling=2):
    canvas = torch.zeros(output_shape)
    positions = get_nd_positions(output_shape, origin=None, coordinates="center")
    small_h = height - 2 * radius
    small_base = base - 2 * radius
    z_pos = torch.linspace(start=-small_h, end=small_h, steps=sampling * small_h)
    x_pos = small_base / 2 * torch.cos(torch.pi * n_cycles * z_pos / small_h)
    y_pos = small_base / 2 * torch.sin(torch.pi * n_cycles * z_pos / small_h)
    origins = torch.stack([x_pos, y_pos, (z_pos / 2).int()], dim=1)
    for local_origin in origins:
        local_sphere = draw_nd_sphere(output_shape, radius, origin=local_origin, positions=positions)
        canvas = torch.logical_or(canvas, local_sphere)
    return canvas


def split_spiral(tensor, check=True, vr=0.5):
    assert 0 < vr < 1, "Expected vr to be in (0,1)"
    positions = get_nd_positions(tensor.shape, origin=None, coordinates="center")
    # 1. find middle z
    border_idx = torch.argwhere(tensor)
    max_z, min_z = border_idx.max(dim=0).values[-1].item(), border_idx.min(dim=0).values[-1].item()
    mid_z = vr * (max_z - min_z) + min_z - 1
    # compute normal and center based on two center slices of the spiral
    if mid_z.is_integer():  # ex: midz=2 -> 1 & 3 (midz-1 ; mid_z+1)
        low = int(mid_z) - 1
        high = int(mid_z) + 1
    else:  # ex: midz=2.5 -> 2 & 3 (midz - 0.5 ; midz +0.5)
        low = int(mid_z)
        high = int(mid_z) + 1
    # compute mean position for each slice
    low_pos = positions[..., low, :]
    high_pos = positions[..., high, :]
    low_filtered_pos = low_pos * tensor[..., low, None]
    high_filtered_pos = high_pos * tensor[..., high, None]
    low_mean = low_filtered_pos.sum(dim=(-3, -2)) / tensor[..., low].sum(dim=(-1, -2))
    high_mean = high_filtered_pos.sum(dim=(-3, -2)) / tensor[..., high].sum(dim=(-1, -2))
    normal = high_mean - low_mean
    center = (high_mean + low_mean) / 2
    mask = draw_nd_split_volume(output_shape=tensor.shape, normal=normal, center=center,
                                discrete=True, positions=positions)
    mask = torch.logical_and(tensor, mask)
    if check:
        mask = label_defragmentation(mask.int() + tensor.int(), label_1=1, label_2=2) == 2
    return mask


####################################################################
#
#                       SYNTHETIC DIVISIONS
#
####################################################################

def mask_plane_division(mother_mask: torch.Tensor,
                        normal_vec: (tuple | list | torch.Tensor),
                        center: (tuple | list),
                        discrete: bool = True,
                        positions: torch.Tensor = None) -> torch.Tensor:
    """
    Apply a division of specified orientation passing through the specified center
    Args:
        mother_mask: int, bool or float tensor containing occupancy values of the mother cell
        normal_vec: vector of the division to use
        center: position through which the division p^lane should pass
        discrete: (bool) if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: positions: optional the position of each voxel
    Returns:
        a mask of one of the sister cells
    """
    split_mask = draw_nd_split_volume(output_shape=mother_mask.shape, normal=normal_vec,
                                      center=center, discrete=discrete, positions=positions)
    return split_mask * mother_mask


def mask_division_through_centroid(mother_mask: torch.Tensor,
                                   normal_vec: (tuple | list),
                                   discrete: bool = True,
                                   positions: torch.Tensor = None) -> torch.Tensor:
    """
    Apply a division of specified orientation passing through the centroid
    Args:
        mother_mask: int, bool or float tensor containing occupancy values of the mother cell
        normal_vec: vector of the division to use
        discrete: (bool) if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: positions: optional the position of each voxel
    Returns:
        a mask of one of the sister cells
    """
    if positions is None:
        positions = get_nd_positions(mother_mask.shape)
    centroid = get_centroid_from_mask(mask=mother_mask, positions=positions)
    return mask_plane_division(mother_mask=mother_mask, normal_vec=normal_vec, center=centroid,
                               discrete=discrete, positions=positions)


def pca_division(mother_mask: torch.Tensor,
                 idx_axis: int,
                 discrete: bool = True,
                 positions: torch.Tensor = None) -> torch.Tensor:
    """
    Given a shape mask, return the mask of one of its daughters,
     the division is orthogonal to one of its principal axes and through the center of mass.
    Args:
        mother_mask: int, bool or float tensor containing occupancy values of the mask
        idx_axis: index of the principal axis to use as normal for division 0, is smallest, -1 is the principal
        discrete: (bool) if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: optional the position of each voxel
    Returns:
        a mask of one of the sister cells
    """
    if positions is None:
        positions = get_nd_positions(mother_mask.shape)
    centroid = get_centroid_from_mask(mask=mother_mask, positions=positions)
    eigen_vecs = get_eigenvec_from_mask(mother_mask)
    # simple div normal can have a bit of stochasticity so round it a bit
    rounded_eigen_vecs = torch.round(eigen_vecs[:, idx_axis])
    return mask_plane_division(mother_mask=mother_mask, normal_vec=rounded_eigen_vecs, center=centroid,
                               discrete=discrete, positions=positions)


def hertwig_division(mother_mask: torch.Tensor,
                     discrete: bool = True,
                     positions: torch.Tensor = None) -> torch.Tensor:
    """
    Given a shape mask, return the mask of one of its daughters,
     the division is orthogonal to its principal elongation axis and through the center of mass.
    Args:
        mother_mask: int, bool or float tensor containing occupancy values of the mask
        discrete: (bool) if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: optional the position of each voxel
    Returns:
        a mask of one of the sister cells
    """
    return pca_division(mother_mask=mother_mask, idx_axis=-1, discrete=discrete, positions=positions)


def anti_hertwig_division(mother_mask: torch.Tensor,
                          discrete: bool = True,
                          positions: torch.Tensor = None) -> torch.Tensor:
    """
    Given a shape mask, return the mask of one of its daughters,
     the division is orthogonal to its last elongation axis and through the center of mass.
    Args:
        mother_mask: int, bool or float tensor containing occupancy values of the mask
        discrete: (bool) if true set the borders as hard 0 or 1, else, soften them between (0,1)
        positions: optional the position of each voxel
    Returns:
        a mask of one of the sister cells
    """
    return pca_division(mother_mask=mother_mask, idx_axis=0, discrete=discrete, positions=positions)


def make_nd_gaussian_kernel(kernel_shape: [list | tuple | torch.Tensor], sigma=1, device_="cpu"):
    """
    Creates a gaussian kernel with the given sigma and given size
    Args:
        kernel_shape: size of the kernel
        sigma: sigma used in gaussian equation
        device_: device on which should be returned the kernel
    Returns:
        tensor gaussian kernel of specified shape on specified device
    """
    # prepare the distances
    indices = get_nd_positions(kernel_shape, device_=device_)
    euler_dists = indices.pow(2).sum(dim=-1).sqrt()
    # gaussian
    N = (2 * torch.pi) ** (len(kernel_shape) / 2) * sigma ** len(kernel_shape)
    gauss = torch.exp(-euler_dists / (2 * sigma ** 2)) / N
    # normalize to a sum of one
    norm_gauss = gauss / torch.sum(gauss)
    return norm_gauss


def get_neighbourhood_kernel(kernel_shape, mode: str = "moore", device_: str = "cpu", **kwargs) -> torch.Tensor:
    """
    Get a kernel of the specified shape with the specified mode
    Args:
        kernel_shape:
        mode: type of filter ("moore", "neumann", "ball", or "gaussian")
        device_: where to store the output kernel
        **kwargs: optional arguments, ex: sigma for gaussian filter
    Returns:
        a kernel tensor of the specified mode
    """
    if mode.lower() == 'ball':
        radii = [k / 2 for k in kernel_shape]
        kernel = draw_nd_ellipsoid(output_shape=kernel_shape, radii=radii, coordinates="center").to(
            device=device_,
            dtype=torch.get_default_dtype())
    elif mode.lower() == 'neumann':
        positions = get_nd_positions(shape=kernel_shape, coordinates="center", device_=device_, normalize=True)
        kernel = positions.abs().sum(-1).le(1).to(device=device_, dtype=torch.get_default_dtype())
    elif mode.lower() == 'moore':
        kernel = torch.ones(size=kernel_shape, device=device_)
    elif mode.lower() in ('gaussian', 'gauss'):
        kernel = make_nd_gaussian_kernel(kernel_shape=kernel_shape, device_=device_, **kwargs)
    else:
        raise NotImplementedError(f"Unknown mode: {mode}")
    return kernel
