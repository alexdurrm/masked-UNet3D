import numpy as np
import torch
from torch.nn import functional as F

# internal
from masked_unet.utils.type_utils import check_label_arrays, check_proba_arrays


#################################################################################
#       																		#
#   							VOXELS_UTILS			  						#
#           Store functions used to prepare and convert arrays					#
#   																			#
#################################################################################

def channel_subset(label_tensor: torch.Tensor, channels: [list | torch.Tensor], bg_label=0) -> torch.Tensor:
    """
    Given a tensor and a list of channels
    Args:
        label_tensor: torch.Tensor (B,...) containing labels
        channels: list of channels to select from input tensor
        bg_label: default label when voxel is not in the list
    Returns:
        input y where non-interest channels are set to bg_label
    """
    # mapping is [bg, 1, bg, 2] if channels are [1, 3]
    n_element = max(len(label_tensor.unique()), len(channels))
    mapping = torch.full((n_element,), fill_value=bg_label).to(label_tensor.device)
    mapping[channels] = torch.arange(len(channels), device=label_tensor.device)
    return torch.index_select(mapping, dim=0, index=label_tensor.view((-1)).int()).view(label_tensor.shape)


@check_proba_arrays(0)
def proba_to_label(array: torch.Tensor, labels=None, dim=-4):
    """
    Given a tensor containing probabilities, return an array containing integer labels
    Args:
        array: array [..., c, ...] containing floating probabilities
        labels: (optional) If given rename the labels obtained by order
        dim: dimension along which are stored classes
    Returns:
        ndarray [...] containing integer labels
    """
    res = torch.argmax(array, dim=dim)  # [..., C,D,H,W]
    # select label subset if required
    if labels is not None:
        # res contains [0,1,2...] we want to relabel [5,6,8,...]
        assert array.shape[1] == len(labels), "Should have as many labels as there are channels in input array"
        mapping = torch.Tensor(labels)
        if isinstance(array, torch.Tensor):
            mapping = mapping.to(array.device)
        res = torch.index_select(mapping, dim=0, index=res.flatten().int()).view(res.shape)
    return res


@check_label_arrays(0)
def one_hot(tensor, num_classes=-1, dim=-1):
    """
    Given an array containing C labels, return one_hot
    Args:
        tensor: torch.Tensor [...]
        num_classes: number of channels c in output
        dim: dimension where to insert the channels
    Returns:
        one_hot tensor of shape [...,c,...]
    """
    out = torch.nn.functional.one_hot(tensor.long(), num_classes)  # [...,c]
    return torch.movedim(out, -1, dim).float()


def compute_pos_weights(cls_repr, alpha=1):
    """
    Given a tensor containing occurrences of different classes, compute a weight for each class
    Such that:    nA * wA + ... + nB * wB = TotWeights
    Args:
        cls_repr: torch.Tensor or numpy array shape [(...,)C] containing occurrences of classes
        alpha: coefficient
    Returns:
    """
    tot_weights = cls_repr.sum(dim=-1, keepdim=True)
    # Compute inverted percentage
    pow_repr = cls_repr ** alpha
    pow_ratio = pow_repr.sum(dim=-1, keepdim=True) / pow_repr
    # normalize
    weights = pow_ratio / (cls_repr * pow_ratio).sum(dim=-1, keepdim=True)
    weights = weights * tot_weights
    return weights


def get_nd_positions(shape: [tuple | list | torch.Tensor],
                     origin: (tuple | list | torch.Tensor) = None,
                     coordinates: str = "center",
                     normalize: bool = False,
                     align_corners: bool = False,
                     return_mesh=True,
                     device_="cpu") -> torch.Tensor | list[torch.Tensor]:
    """
    Given a shape [H,...,W] with D dims returns a shape [H,...,W,D] containing position of each voxel in a space
    Args:
        shape: list or tuple of integer indicating the output space shape
        origin: tensor of shape [N,]
                It indicates where to put the origin (0,0,0] of the space.
                origin must be given as absolute coordinates
                (the one that would be used for indexing), not normalized.
        coordinates: "center" or "corner", defines which grid we use
        normalize: (bool) indicating if the output space should be normalized between (-1,1)
        align_corners: (bool) indicating if the center of the voxel of its top-left corner is used as position
        return_mesh: if should return the positions as a mesh or as list
        device_: "cpu" or "gpu", where to store the returned tensor
    Returns:
        torch.Tensor [H,...,W,D] containing positions of each voxel in the D-dimensional space
    """
    # handle anchoring system
    origin = [0] * len(shape) if origin is None else origin
    assert len(origin) == len(shape), "Anchor should of in the same dimensionality as the expected output space"
    if coordinates == "center":
        origin = [o + (s - 1) / 2 for o, s in zip(origin, shape)]
    elif coordinates == "corner":
        pass
    else:
        raise NotImplementedError(f"Unknown coordinates system {coordinates}")
    borders = [(0 - o, (s - 1) - o) for s, o in zip(shape, origin)]
    # if align_corner is true, shift the raw positions by 0.5
    if align_corners:
        borders = [(start - 0.5, stop - 0.5) for start, stop in borders]
    # If normalize is true, get the highest point value and divide positions by it
    if normalize:
        norm = max([max(abs(start), abs(stop)) for start, stop in borders])  # get max value of all coordinates
        borders = [(start / norm, stop / norm) for start, stop in borders]
    loc_s = [torch.linspace(a, b, s, device=device_, dtype=torch.float) for (a, b), s in zip(borders, shape)]
    if return_mesh:
        return torch.stack(torch.meshgrid(loc_s, indexing='ij'), dim=-1)
    else:
        return loc_s


def unfold_3d(tensor: torch.Tensor, kernel_size: [int | tuple], dilation: [int | tuple] = 1,
              padding: [int | str | tuple] = 0, stride: [int | tuple] = 1, groups=1) -> torch.Tensor:
    """
    From https://github.com/f-dangel/unfoldNd/blob/main/unfoldNd/unfold.py
    Extracts sliding local blocks from a batched input tensor. Also known as im2col.

    Pytorch functional that accepts 5d tensors. Acts like
    ``torch.nn.functional.unfold`` for a 4d input. Uses one-hot convolution under the
    hood.

    See docs at https://pytorch.org/docs/stable/nn.functional.html#unfold.
    """
    assert tensor.ndim == 5, "Expected a tensor of shape [B,C,D,H,W]"
    batch_size = tensor.shape[0]
    # prepare one-hot convolution kernel
    kernel_size = (kernel_size,) * 3 if isinstance(kernel_size, int) else kernel_size
    kernel_size_numel = int(np.prod(kernel_size))
    assert len(kernel_size) == 3, "Wrong kernel size"
    # 1. Make kernel weights
    repeat = [groups, 1] + [1] * len(kernel_size)
    weight = (torch.eye(kernel_size_numel, device=tensor.device, dtype=tensor.dtype)
              .reshape((kernel_size_numel, 1, *kernel_size))
              .repeat(*repeat))
    # 2. Unfold through convolution
    unfold = F.conv3d(
        tensor,
        weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups
    )  # [B,N*G,D',H',W']
    # reshape to fit expected shape
    unfold = unfold.reshape(batch_size, groups, kernel_size_numel, *unfold.shape[2:])  # [B,G,N,D',H',W']
    return unfold


def unfold_nd(tensor: torch.Tensor, kernel_size: [int | tuple], dilation: [int | tuple] = 1,
              padding: [int | str | tuple] = 0, stride: [int | tuple] = 1) -> torch.Tensor:
    """

    Args:
        tensor: tensor of shape [B,C,D,...] where B is the batch dimension and C in the channel dim
        kernel_size:  the size of the sliding blocks
        dilation: a parameter that controls the stride of elements within the neighborhood. Default: 1
        padding: implicit zero padding to be added on both sides of input. Default: 0
        stride: the stride of the sliding blocks in the input spatial dimensions. Default: 1
    Returns:
        unfolded tensor of shape [B, C, N, D', ...'] where N is the neighbourhood dimension
    """
    # B: batch, C: channels, D,H,W: spatial dims, N:neighbours
    B, C, D, *_ = tensor.shape
    if tensor.ndim == 5:
        unfolded = unfold_3d(tensor, kernel_size=kernel_size, dilation=dilation, padding=padding,
                             stride=stride, groups=C)  # [B,C,N,D',H',W']
    elif tensor.ndim == 4:
        unfolded = F.unfold(tensor, kernel_size=kernel_size, dilation=dilation, padding=padding,
                            stride=stride)  # [B, C*N, D'*H']
        if padding == "same":
            D_prime = D
        else:
            pad = 0 if isinstance(padding, str) else padding
            p = pad if isinstance(padding, int) else pad[0]
            dil = dilation if isinstance(dilation, int) else dilation[0]
            ker = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
            s = stride if isinstance(stride, int) else stride[0]
            D_prime = (D + 2 * p - dil * (ker - 1) - 1) // s + 1
        unfolded = unfolded.view(B, C, unfolded.shape[1] // C, D_prime, -1)  # [B, C, N, D', H']
    elif tensor.ndim == 3:
        unfolded = F.unfold(tensor, kernel_size=kernel_size, dilation=dilation, padding=padding,
                            stride=stride)  # [B, C*N, D']
        unfolded = unfolded.view(B, C, unfolded.shape[1] // C, -1)  # [B, C, N, D']
    else:
        raise NotImplementedError(f"Not implemented for dim {tensor.ndim - 2}")
    return unfolded  # [B,C,N,D', ...']


def unravel_index(idx, dims) -> torch.Tensor:
    r"""
    https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/ops/cubify.html#cubify
    Equivalent to np.unravel_index
    Args:
      idx: A LongTensor whose elements are indices into the
          flattened version of an array of dimensions dims.
      dims: The shape of the array to be indexed.
    Implemented only for dims=(N, H, W, D)
    """
    if len(dims) != 4:
        raise ValueError("Expects a 4-element list.")
    N, H, W, D = dims
    n = idx // (H * W * D)
    h = (idx - n * H * W * D) // (W * D)
    w = (idx - n * H * W * D - h * W * D) // D
    d = idx - n * H * W * D - h * W * D - w * D
    return torch.stack((n, h, w, d), dim=1)


def ravel_index(idx, dims) -> torch.Tensor:
    """
    https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/ops/cubify.html#cubify
    Computes the linear index in an array of shape dims.
    It performs the reverse functionality of unravel_index
    Args:
      idx: A LongTensor of shape (N, 3). Each row corresponds to indices into an
          array of dimensions dims.
      dims: The shape of the array to be indexed.
    Implemented only for dims=(H, W, D)
    """
    if len(dims) != 3:
        raise ValueError("Expects a 3-element list")
    if idx.shape[1] != 3:
        raise ValueError("Expects an index tensor of shape Nx3")
    H, W, D = dims
    linind = idx[:, 0] * W * D + idx[:, 1] * D + idx[:, 2]
    return linind


def get_eigenvec_from_pos(positions: torch.Tensor, center: bool, allow_symmetric: bool = False) -> torch.Tensor:
    """
    Given positions, compute the principal axes using the inertia matrix
    Args:
        positions: torch.Tensor shape [N, D] where D is the number of dimensions and N the number of samples,
                    each sample is a position
        center: (bool) if should center the positions
        allow_symmetric: If true the returned eigenvectors should have a det=1
    Returns:
        tensor [D, D] containing the eigenvector columns sorted by their eigenvalues
    """
    if center:
        ortho_center = torch.mean(positions, dim=-2)  # [D]
        # 2. computes inertia matrix
        positions = positions - ortho_center  # [N, D]
    inertia_mat = torch.einsum("np,nq->npq", positions, positions).mean(dim=0).float()  # [D, D]
    # 3. get eigenvectors and sort them by importance
    eig_vals, eigen_vecs = torch.linalg.eigh(inertia_mat)  # [D] & [D,D]
    # sort eigenvectors by importance
    eigen_vecs = eigen_vecs[:, torch.argsort(eig_vals)]  # [D, D]
    if not allow_symmetric:
        # ensure eigenvectors are orthogonal in direct rotation
        eigen_vecs *= torch.linalg.det(eigen_vecs)  # [D, D]
    return eigen_vecs


def post_process(y_hat, y):
    """ Given a network prediction [B,C,D,H,W] returns a labelised version [B,D,H,W] setting all background values to 0"""
    return (proba_to_label(y_hat[..., -2:, :, :, :], dim=-4) + 1) * (y != 0) # [0, 1, 2]
