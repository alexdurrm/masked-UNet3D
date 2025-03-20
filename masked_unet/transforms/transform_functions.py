from itertools import product

import torch
from masked_unet.utils.type_utils import check_proba_arrays
from masked_unet.utils.voxels_utils import get_eigenvec_from_pos
from torch.nn import functional as F
from torch.nn.functional import conv3d

try:
    from masked_unet.Connected_components_PyTorch.cc_torch.connected_components import connected_components_labeling
    has_cc_torch = True
except ImportError:
    from scipy.ndimage import generate_binary_structure, label as count_connex
    has_cc_torch = False

# internal
from masked_unet.utils.voxels_utils import check_label_arrays, proba_to_label, unfold_nd


def get_connected_components(tensor: torch.Tensor):
    if has_cc_torch:
        labelled_tensor = connected_components_labeling(torch.to(torch.uint8))
        num_features = labelled_tensor.max()
    else:
        structure = generate_binary_structure(3, 2)
        labelled_tensor, num_features = count_connex(tensor, structure=structure)
        labelled_tensor = torch.from_numpy(labelled_tensor)
    return labelled_tensor, num_features


@check_label_arrays(0)
def label_defragmentation(tensor: torch.Tensor, label_1: int = 1, label_2: int = 2):
    """
    Given a labeled array containing multiple regions, swap labels to obtain one connex region per label.
    Does absolutely reduce the connexity to 2 if regions are included into one another.
    Args:
        tensor: shape [w,(d,)h], has to be integer
        label_1: (int) label to defragment.
        label_2: (int) label to defragment.
    Returns:
        The input tensor in which the smallest connex regions has been swapped
    """
    assert 2 <= tensor.ndim <= 3, "Input should be 2d or 3d"
    assert torch.isin(torch.Tensor([label_1, label_2]), tensor.unique()).all(), "Indicated labels are not there"
    out = tensor.clone()
    # Get connex regions from labels masks
    labelled_tensor1, num_features1 = get_connected_components(torch.eq(tensor, label_1))
    labelled_tensor2, num_features2 = get_connected_components(torch.eq(tensor, label_2))
    assert (num_features1 != 0), "Expect at least one connected component in label 1"  # assume at least 1 CC
    assert (num_features2 != 0), "Expect at least one connected component in label 2"  # assume at least 1 CC
    # Extract label and size of each connex region
    labels1, counts1 = torch.unique(labelled_tensor1, return_counts=True)
    labels2, counts2 = torch.unique(labelled_tensor2, return_counts=True)
    # Sort labels by size, remove bg region (index 0 before sort) and biggest region (index -1 after sort).
    labels_to_mask_1 = [l for l, _ in sorted(zip(labels1[1:], counts1[1:]), key=lambda x: x[1])][:-1]
    labels_to_mask_2 = [l for l, _ in sorted(zip(labels2[1:], counts2[1:]), key=lambda x: x[1])][:-1]
    # Swap labels of the smaller connex regions
    out[torch.isin(labelled_tensor1, torch.Tensor(labels_to_mask_1))] = label_2
    out[torch.isin(labelled_tensor2, torch.Tensor(labels_to_mask_2))] = label_1
    return out


def majority_pool(tensor: torch.Tensor, kernel_size=3,
                  padding: [int | str] = "same", return_indices=False,
                  ignore_label=-1, **kwargs) -> torch.Tensor:
    """
    Like a maxPool or MeanPool3d except it is the most seen value that is used
    Args:
        tensor: shape [B,C,D,H,W], containing
        kernel_size:
        padding:
        return_indices:
        ignore_label: if should ignore a label, default -1
    Returns:
        tensor of shape [B,D',H',W'] or named tuple (values, indices)
    """
    assert tensor.ndim == 5, "Expected a tensor of shape [B,C,D,H,W]"
    unfolded = unfold_nd(tensor, kernel_size=kernel_size, padding=padding, **kwargs)  # [B,C, N, D',H',W']
    if ignore_label >= 0:
        unfolded = unfolded.float()
        unfolded[unfolded == ignore_label] = float("nan")
    if return_indices:
        out = torch.mode(unfolded, dim=2).indices
    else:
        out = torch.mode(unfolded, dim=2).values  # [B, D',H',W']
    if ignore_label >= 0:
        out = torch.nan_to_num(out, nan=ignore_label).to(tensor.dtype) * tensor.ne(ignore_label)
    return out


#################################################################################
#                                                                               #
#             TRANSFORMS CONTAINS FUNCTIONS TO PREPROCESS TENSORS               #
#                                                                               #
#################################################################################


def get_label_mask(tensor: torch.Tensor, mask_labels: [int | torch.Tensor] = 0, invert: bool = False,
                   dim: int = -4) -> torch.Tensor:
    """
    Given a tensor of shape [B,(C,),...] returns the mask of the given label
    If tensor intensity is given, consider maximum activations as label
    Args:
        tensor: tensor [B,(C,),...] containing either intensity (if floating) or labels
        mask_labels: label or multiple labels to use a mask value 0
        invert: if should revert the values 0 and 1 of the mask
        dim: if tensor has multiple channels, indicate on which dimension
    Returns:
        mask of the label, shape [B,...]
    """
    if torch.is_floating_point(tensor):
        tensor = torch.unsqueeze(proba_to_label(tensor, dim=dim), dim=dim)
    return torch.isin(tensor, mask_labels, invert=invert)


@check_proba_arrays(0)
def insert_mask_label(tensor: torch.Tensor, mask_labels: [int | torch.Tensor] = 0, dim=-4,
                      invert=False) -> torch.Tensor:
    """
    Add a mask of the given label at the specified dim, insert the mask at index 0
    Args:
        tensor:
        mask_labels: labels to be marked as 0s
        dim: dimension along which to put the mask
        invert: if should revert the values 0 and 1 of the mask
    Returns:
        tensor with inserted mask
    """
    mask = get_label_mask(tensor, mask_labels=mask_labels, invert=invert, dim=dim)
    return torch.cat([mask, tensor], dim=dim)


#################################################################################
#                                                                               #
#                               Affine Transforms  						        #
#                   Modules to apply targets with affine matrix                 #
#                                                                               #
#################################################################################

def apply_affine_matrix(tensor: torch.Tensor, op_mat: torch.Tensor,
                        mode: str = 'nearest',
                        origin: [str | tuple | list | torch.Tensor] = "center",
                        reshape: bool = False,
                        align_corners: bool = True,
                        padding_mode: str = "zeros",
                        matrix_coords: bool = True) -> torch.Tensor:
    """
    # https://discuss.pytorch.org/t/how-to-rotate-a-cube-with-simple-rotation-matrix/84738
    Args:
        tensor: torch.Tensor of shape [(N,(...,))(d),h,w] only the last dims are rotated
        op_mat: (3x3|3x4) matrix or Nx(2x3|3x4)
        mode: interpolation mode, "nearest", "bilinear", "bicubic"
        origin: position of the coordinate origin, can be "center" or "corner" of the volume, or specific position
        reshape: bool, if it should reshape the output to contain the whole original volume
        align_corners: for interpolation, if True consider extrema -1 and 1 as center of the extreme pixels,
            otherwise consider their corners
        padding_mode: padding outside of grid values 'zeros', 'border', 'reflection'
        matrix_coords: If should apply a tensor rotation or an image rotation (swap X and Y  if 2D or X and Z if 3D)
    Returns:
        torch.Tensor of shape [(N,(...,)(D,)H,W]
    """
    # 0.1. Reshape rotation matrix
    assert op_mat.ndim in (2, 3), f"Invalid rotation matrix, expected 2 or 3 dims, got {op_mat.ndim}"
    op_mat = op_mat.view(*(1,) * (3 - op_mat.ndim), *op_mat.shape)
    N_rot, dim_rot, in_rot = op_mat.shape
    # check dim is either 2 or 3
    assert dim_rot in (2, 3), "Only works for 2D or 3D rotations"
    if in_rot == dim_rot:
        op_mat = torch.cat([op_mat, torch.zeros(N_rot, dim_rot, 1, device=op_mat.device)], dim=-1)
    assert op_mat.shape[-1] == dim_rot + 1, f"Invalid rotation matrix shape {op_mat.shape}"

    # 0.2. Reshape input tensor
    assert tensor.ndim >= dim_rot, f"Given the rotation dimension, expected tensor dim {dim_rot}, got {tensor.ndim}"
    original_shape = tensor.shape
    in_shape = torch.IntTensor(list(original_shape[-dim_rot:])).to(op_mat.device)
    # consider N_in before C_in: Only case where it might be a problem is for cross_rotations
    tensor = tensor.view(*original_shape[:-dim_rot], *(1,) * (2 + dim_rot - tensor.ndim), *in_shape)
    N_in, C_in = tensor.shape[:2]

    # 0.3. Reshape origin and ensure position 0,0 is at center, given origins are anchored top left
    alignment = 1 if align_corners else 0
    if isinstance(origin, str):
        if origin == "center":
            origin = torch.Tensor([[0] * dim_rot])
        elif origin == "corner":
            origin = - (in_shape - alignment) / 2
        else:
            raise ValueError(f"Not Implemented for origin: {origin}")
    else:
        origin = origin - (in_shape - alignment) / 2
    # format the origin
    origin = origin.view(-1, dim_rot)
    N_center = origin.shape[0]

    # 0.4. Define number of operations to do
    N_out = max(N_rot, N_in, N_center)
    N_mat = max(N_rot, N_center)
    assert N_in == 1 or N_in == N_out, f"Invalid batch size, should be 1 or {N_out}"
    assert N_rot == 1 or N_rot == N_out, f"Invalid number of rotations, should be 1 or {N_out}"
    assert N_center == 1 or N_center == N_out, f"Invalid number origins, should be 1 or {N_out}"

    # 0.5. Get output shape: common to all batch
    if reshape:
        iter_bounds = product(*zip(in_shape, [0] * dim_rot))
        in_bounds = torch.Tensor([x for x in iter_bounds]).T.to(op_mat.device)
        out_bounds = torch.matmul(op_mat[:, :, :dim_rot], in_bounds)  # [N, dim, 2^dim]
        out_shape = (out_bounds.max(dim=-1).values - out_bounds.min(dim=-1).values).max(dim=0).values
    else:
        out_shape = in_shape  # the last dimensions

    # 1.1. construct rotation matrix
    inv_rot = torch.inverse(op_mat[:, :, :-1])
    shift = op_mat[:, :, -1:]
    z = torch.eye(dim_rot, dim_rot, device=op_mat.device)
    if matrix_coords:  # If matrix rotation flip first and last dims to be coherent with grid_sample
        z = z.flip(-1)
    z_prime = (2 / (in_shape - alignment)) * z
    z_sec = (((out_shape - alignment) / 2) * z).T

    # 1.2. Normalize so that outputs are relative to the grid
    rot_mat = z_prime @ inv_rot @ z_sec  # M"=Z'(M^-1)Z"
    shift_prime = torch.matmul(z_prime.view(1, dim_rot, dim_rot),
                               (origin.view(-1, dim_rot, 1) - torch.matmul(inv_rot, shift)))  # S"=Z'(O-(M^-1)S)

    op_mat = torch.concat([rot_mat.expand(N_mat, -1, -1),
                           shift_prime.expand(N_mat, -1, -1)], dim=-1)  # [NRot, R, R+1]

    # 2. Get flow field (original pos for each pixel)
    # field crée le field I de la forme size avant de faire MxI
    field = F.affine_grid(theta=op_mat.expand(N_mat, dim_rot, dim_rot + 1),  # [(N,)(2x3|3x4)]
                          size=[N_mat, C_in, *map(int, out_shape)],  # [N,C,(D,)H,W]
                          align_corners=align_corners)  # [N,(D,)H,W,2|3]

    # 3. sample input shape with given flow field
    rotated = F.grid_sample(input=tensor.expand(N_out, C_in, *map(int, in_shape)).float(),  # [N,?,(d,)h,w]
                            grid=field.expand(N_out, *map(int, out_shape), dim_rot),  # [N,(D,)H,W,(2|3)]
                            mode=mode, padding_mode=padding_mode, align_corners=align_corners)  # [N,...,(D,)H,W]

    # 4. return output shape (consider N_out before C_in)
    final_shape = list(map(int, out_shape))
    if N_out != 1 or len(final_shape) < len(original_shape):
        final_shape.insert(0, N_out)
    if C_in != 1 or len(final_shape) < len(original_shape):
        final_shape.insert(1, C_in)
    return rotated.to(tensor.dtype).view(*final_shape)  # [(N,)(?,)(D),H,W]


#################################################################################
#                                                                               #
#                        CROPPING AND PADDING FUNCTIONS 				        #
#                                                                               #
#################################################################################

def get_padding_to_add(input_shape: [list | tuple | torch.Tensor | torch.Size],
                       output_shape: [list | tuple | torch.Tensor | torch.Size],
                       centered: bool = True) -> tuple:
    """
    Function to retrieve the padding tuples needed for an input to be of the expected shape.
    If output shape has less dims than input shape consider that we take last dims.
    Args:
        input_shape: tuple of size N giving input shape
        output_shape: tuple of size N giving output expected shape
        centered: (bool) if padding should be done symmetrically or not
    Returns:
        tuple usable for padding
    """
    assert len(output_shape) <= len(input_shape), "Output shape should have as much or less dims as input shape"
    # construct diff from right to left dims
    diff = torch.Tensor([output_shape[i] - input_shape[i] for i in range(-1, -len(output_shape) - 1, -1)])
    pads = torch.zeros((2 * len(output_shape),))
    if centered:
        pads[1::2] = diff // 2
    else:
        pads[1::2] = torch.Tensor([torch.randint(0, int(d) + 1, (1,)) for d in diff])
    pads[::2] = diff - pads[1::2]
    pads = tuple([int(p) for p in pads])
    return pads


def pad_tensor_sequence(sequence: list[torch.Tensor],
                        centered: bool = True,
                        mode: str = "constant",
                        value=None, new_dim=True) -> torch.Tensor:
    """
    Given a list of tensor, pad them accordingly, so they all can fit a batch
    Stack them along dimension 0.
    Args:
        sequence: list of Tensor of len B.
        centered: (bool) if the padding should be the same on both sides
        mode: {"constant", "reflect", "replicate", "circular"} padding mode
        value: fill value for "constant" mode, default:0.
        new_dim: if should stack along a new dim (0) or an existing one (0)
    Returns:
        Tensor batch containing the padded arrays in shape [B,...]
    """
    # retrieve the biggest shape
    shapes = torch.Tensor([s.shape for s in sequence])  # [N,B, ...]
    max_shape = torch.max(shapes, dim=0).values
    # compute needed padding
    pads = [get_padding_to_add(s, max_shape, centered=centered) for s in shapes]
    # do padding and concat along dim 0
    if new_dim:
        batch = torch.stack([F.pad(tensor, p, mode, value) for tensor, p in zip(sequence, pads)], dim=0)
    else:
        batch = torch.cat([F.pad(tensor, p, mode, value) for tensor, p in zip(sequence, pads)], dim=0)
    return batch


def crop_nd_roi(tensor: torch.Tensor,
                bg_label: int = 0,
                dims: [int | tuple | list | torch.Tensor] = None):
    """
    Given a tensor crop the background label out of the given dimensions
    Args:
        tensor: input tensor to crop.
        bg_label: label considered as outside the region of interest.
        dims: dimensions along which we can crop a roi, default None crops on all dimensions.
    Returns:
        cropped tensor region of interest
    """
    if dims is None:
        dims = list(range(tensor.ndim))
    elif isinstance(dims, int):
        dims = [dims]
    dims = [d if d >= 0 else tensor.ndim + d for d in dims]
    # select positions of interest region
    border_idx = torch.argwhere(get_label_mask(tensor, mask_labels=bg_label, invert=True))
    # initialize slices of the cropping to be ":"
    if len(border_idx) > 0:
        # get minimum and maximum index positions of ROI
        min_i, max_i = torch.min(border_idx, dim=0).values, torch.max(border_idx, dim=0).values
        # update slices on specified dims
        slicing = [slice(int(min_i[d]), int(max_i[d]) + 1) if d in dims else slice(None) for d in range(tensor.ndim)]
        tensor = tensor[slicing]
    return tensor


def add_channels(tensor: torch.Tensor,
                 n_channels: int,
                 channel_type: str,
                 dim: int) -> torch.Tensor:
    """
    Add layers to the given data at the given dimension.
    Args:
        tensor: input data
        n_channels: number of channels to add
        channel_type: how to initialize the new channels
        dim: dimension along which to add channels
    Returns:
        return tensor of shape tensor of shape [...c+n...]
    """
    # initialize hidden channels with specified method
    new_shape = list(tensor.shape)
    repeat_val = [1] * tensor.ndim
    repeat_val[dim] = n_channels
    if channel_type == "repeat":
        out = tensor.repeat(*new_shape)
    else:
        new_shape[dim] = n_channels
        if channel_type == "zero":
            channels = torch.zeros(new_shape, device=tensor.device)
        elif channel_type == "one":
            channels = torch.ones(new_shape, device=tensor.device)
        elif channel_type == "random":
            channels = torch.rand(new_shape, device=tensor.device)
        elif channel_type == "min":
            channels = torch.min(tensor, dim=dim).values.repeat(repeat_val)
        elif channel_type == "max":
            channels = torch.max(tensor, dim=dim).values.repeat(repeat_val)
        elif channel_type == "mask":
            channels = get_label_mask(tensor, mask_labels=0, invert=True, dim=dim)
        elif channel_type == "inv_mask":
            channels = get_label_mask(tensor, mask_labels=0, invert=False, dim=dim)
        else:
            raise NotImplementedError(f"Unknown channel type {channel_type}")
        out = torch.cat([tensor, channels], dim=dim)
    return out


#################################################################################
#                                                                               #
#               Functions applicable on probability tensors only  				#
#                                                                               #
#################################################################################


def add_gaussian_noise(tensor: torch.Tensor,
                       mean: [torch.Tensor | float] = 0,
                       std: [torch.Tensor | float] = 1,
                       dim: [int | tuple | list] = None):
    """
    Add uniform noise to the data
    Args:
        tensor: tensor of probabilities.
        mean: Mean of the gaussian noise.
        std: standard deviation of the gaussian noise.
        dim: Dimensions along which to put random values, other dims will be invariant.
            Default None gets all dimension random data.
    Returns:
        tensor of noised data.
    """
    assert torch.is_floating_point(tensor), "Tensor should be composed of floating values to add noise"
    if dim is None:
        noise_shape = tensor.shape
    else:
        # set unwanted dims to 1
        dim = [dim] if isinstance(dim, int) else dim
        dim = torch.Tensor([d % tensor.ndim for d in dim])
        noise_shape = tuple([tensor.shape[i] if i in dim else 1 for i in range(tensor.ndim)])
    noise = std * torch.randn(size=noise_shape, device=tensor.device) + mean
    return tensor + noise


def derivative3d(tensor: torch.Tensor, padding="same", deriv_mode: str = "right") -> torch.Tensor:
    """
    Given a tensor, return its derivative
    Args:
        tensor: tensor [N,D,H,W]
        padding: padding to apply during convolution
        deriv_mode: Which derivative it should apply, on the left, the right, or the center
    Returns:
        derivative of the mask, 0 represent no variation, 1 represents a variation
        of the shape [N,3,D,H,W]
    """
    # Define convolution kernels to find interfaces where voxels are different
    if deriv_mode.lower() == "right":
        dxyz = torch.zeros(size=(3, 1, 2, 2, 2), device=tensor.device)
        dxyz[:, :, 0, 0, 0] = -1
        dxyz[0, :, 1, 0, 0] = 1
        dxyz[1, :, 0, 1, 0] = 1
        dxyz[2, :, 0, 0, 1] = 1
    elif deriv_mode.lower() == "left":
        dxyz = torch.zeros(size=(3, 1, 2, 2, 2), device=tensor.device)
        dxyz[:, :, 0, 0, 0] = 1
        dxyz[0, :, 1, 0, 0] = -1
        dxyz[1, :, 0, 1, 0] = -1
        dxyz[2, :, 0, 0, 1] = -1
    elif deriv_mode.lower() == "center":
        dxyz = torch.zeros(size=(3, 1, 3, 3, 3), device=tensor.device)
        dxyz[0, :, 0, 0, 0] = -1  # along dx
        dxyz[0, :, 2, 0, 0] = 1
        dxyz[1, :, 0, 0, 0] = -1  # along dy
        dxyz[1, :, 0, 2, 0] = 1
        dxyz[2, :, 0, 0, 0] = -1  # along dz
        dxyz[2, :, 0, 0, 2] = 1
    else:
        raise ValueError(f"derivate_mode should be either 'center', 'left' or 'right', got: {deriv_mode}")
    return conv3d(tensor.unsqueeze(1), dxyz, padding=padding)  # [N, 3, D, H, W]


@check_label_arrays(0)
def get_interface_pos3d(pred: torch.Tensor, labels: [tuple | list]) -> torch.Tensor:
    """
    Given a label array return the index of the interfaces for which given labels are in contact
    Args:
        pred: tensor containing label values [D,H,W]
        labels: tuple of ints indicating the labels of the interface
    Returns:
        tensor [Z, 3] indicating the positions for each element of the batch
    """
    mask_interfaces = get_mask_interface3d(pred.unsqueeze(0))[0]  # [3, D, H, W]
    interface_pos = mask_interfaces.nonzero()  # [Z, 4]
    axis, dxyz = interface_pos[:, 0].long(), interface_pos[:, 1:].float()  # [Z,], [Z, 3]
    mask_delta = torch.zeros_like(dxyz).index_fill_(dim=1, index=axis, value=0.5)  # shift some positions by 0.5
    dxyz += mask_delta
    return dxyz  # [Z, 3]


@check_label_arrays(0)
def get_mask_interface3d(pred: torch.Tensor, labels: [tuple | list]) -> torch.Tensor:
    """
    Given a label array return
    Args:
        pred: tensor containing label values of shape [B,D,H,W]
        labels: tuple of ints indicating the labels of the interface
    Returns:
        the mask containing positions where an interface is detected between two labels [B,3,D,H,W]
    """
    mask_interfaces = torch.stack(
        [derivative3d(pred.eq(l).float()).ne(0) for l in labels],
        dim=-1).all(-1)  # [N, 3, D, H, W]
    return mask_interfaces


def pat_registration_params(x_points: torch.Tensor, y_points: torch.Tensor, allow_symmetric: bool = False):
    """
    Compute the rotation and center point needed to perform a principal axis registration.
    Those parameters are applicable to transform pred into target.
    Implemented from paper:
    https://web.archive.org/web/20200318125546id_/http://jnm.snmjournals.org/content/31/10/1717.full.pdf
    Args:
        x_points: tensor [N, D] where N is the number of samples and D the dimensionality of the space
        y_points: tensor [N, D] where N is the number of samples and D the dimensionality of the space
        allow_symmetric: If returned rotation_matrix can be also mirroring
    Returns:
        rotation matrix [D,D] and positions of both centers [D]
    """
    # 1. compute centers
    x_center = torch.mean(x_points, dim=-2)  # [D]
    y_center = torch.mean(y_points, dim=-2)
    # 2. get eigenvectors
    x_ap = x_points - x_center  # [N, D]
    y_ap = y_points - y_center  # [N, D]
    eigen_x = get_eigenvec_from_pos(x_ap, center=False, allow_symmetric=allow_symmetric)
    eigen_y = get_eigenvec_from_pos(y_ap, center=False, allow_symmetric=allow_symmetric)
    # 3. get rotation matrix
    mat_rot = eigen_y @ eigen_x.T  # [D, D]
    return mat_rot, x_center, y_center  # [D, D] & [D]


def pat_registration_interface3d(x: torch.Tensor, y: torch.Tensor, labels: [tuple | list],
                                 reshape: bool = True, pre_process_fn=None,
                                 allow_symmetric: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given two volumes, rotate and shift them so that the interfaces between the two labels are superposed.
    Superpose the center of rotations, and their principal axes.
    Args:
        x: tensor of shape [(c,)d, h, w]
        y: tensor of shape [(c,)d, h, w]
        labels: labels for which we compute hte interface
        reshape: if should reshape the registered images, else might crop the roi
        pre_process_fn: (optional function to transform x or y to label array)
        allow_symmetric: If registration can be done with symetrics
    Returns:
        registered tensors of shape [(c,)D,H,W]
    """
    dim = 3
    assert x.shape[-dim:] == y.shape[-dim:], "expected x and y to be the same shapes"
    # 0. apply pre-process function if needed
    x_label = pre_process_fn(x) if torch.is_floating_point(x) else x
    x_label = x_label.view(-1, *x_label.shape[-dim:])
    y_label = pre_process_fn(y) if torch.is_floating_point(y) else y
    y_label = y_label.view(-1, *y_label.shape[-dim:])
    mat_rots, x_centers, y_centers = torch.Tensor().to(x.device), torch.Tensor().to(x.device), torch.Tensor().to(
        x.device)
    for x_l, y_l in zip(x_label, y_label):
        # 1. get positions of interface voxels
        idx_interface_x = get_interface_pos3d(x_l, labels=labels)
        idx_interface_y = get_interface_pos3d(y_l, labels=labels)
        if not torch.numel(idx_interface_x) or not torch.numel(idx_interface_y):
            return x, y
        # 2. Get PAT parameters to fit x on y
        mat_rot, x_center, y_center = pat_registration_params(idx_interface_x, idx_interface_y, allow_symmetric)
        mat_rots = torch.cat([mat_rots, mat_rot[None]], dim=0)
        x_centers = torch.cat([x_centers, x_center[None]], dim=0)
        y_centers = torch.cat([y_centers, y_center[None]], dim=0)
    # 3. Rotate x and shift y
    reg_x = apply_affine_matrix(x, mat_rots, origin=x_centers, reshape=reshape, padding_mode="border")
    reg_y = apply_affine_matrix(y, torch.diag(torch.Tensor([1] * dim)).to(y.device), origin=y_centers,
                                padding_mode="border", reshape=reshape)
    # 4. Handle the new shapes: pad them together
    if reshape:
        max_shape = tuple([max(sx, sy) for sx, sy in zip(reg_x.shape[-dim:], reg_y.shape[-dim:])])
        pad_x = get_padding_to_add(reg_x.shape[-dim:], max_shape, centered=True)
        pad_y = get_padding_to_add(reg_y.shape[-dim:], max_shape, centered=True)
        # do padding and concat along dim 0
        try:
            reg_x = F.pad(reg_x, pad_x, mode="replicate")
            reg_y = F.pad(reg_y, pad_y, mode="replicate")
        except NotImplementedError:
            reg_x = F.pad(reg_x, pad_x, mode="constant", value=0)
            reg_y = F.pad(reg_y, pad_y, mode="constant", value=0)
    return reg_x, reg_y


def swap_dims(tensor: torch.Tensor, dims_to_modify=None) -> torch.Tensor:
    """
    Takes an n-dimensional tensor and shuffles (permutes) only specified dimensions.

    Args:
        tensor (torch.Tensor): Input tensor of any shape.
        dims_to_modify (list or None): List of dimensions to modify. If None, all dimensions are modified.

    Returns:
        torch.Tensor: A new tensor with selected dimensions permuted.
    """
    # Get the total dimensions of the tensor
    all_dims = list(range(tensor.ndim))
    # If no specific dimensions are provided, modify all dimensions
    if dims_to_modify is None:
        dims_to_modify = all_dims
    else:
        # ensure every dim index is positive
        dims_to_modify = [tensor.ndim + d if d < 0 else d for d in dims_to_modify]
    # Create a mapping from old indices to shuffled ones
    dim_map = {old: new for old, new in zip(sorted(dims_to_modify), dims_to_modify)}
    # Generate the new order of dimensions
    new_dim_order = [dim_map[d] if d in dim_map else d for d in all_dims]
    # Apply permutation
    permuted_tensor = tensor.permute(*new_dim_order)
    return permuted_tensor.contiguous()


@check_label_arrays(0)
def swap_labels(tensor: torch.Tensor, label1: int, label2: int) -> torch.Tensor:
    """
    Given a tensor containing labels swap its labels
    Args:
        tensor: tensor containing label values
        label1: label to exchange
        label2: label to exchange
    Returns:
        tensor with swapped labels
    """
    swap_tensor = tensor.clone()
    swap_tensor[torch.eq(tensor, label1)] = label2
    swap_tensor[torch.eq(tensor, label2)] = label1
    return swap_tensor
