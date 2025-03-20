import numpy as np
import torch

# internal
from masked_unet.utils.type_utils import check_label_arrays


@check_label_arrays(0)
def volume_ratio(volume: [torch.Tensor | np.ndarray],
                 label1: int = 1, label2: int = 2,
                 dim: [int | tuple] = None) -> torch.Tensor:
    """
    Calculates the volume-ratio between the regions defined by label 1 and label 2
    Args:
        volume: torch.Tensor containing labels
        label1: integer label to compare
        label2: integer label to compare
        dim: dimensions along which to reduce the volume ratio, by default all of them
    Returns:
        volume-ratio as a float, 0 is same volume, 1 is absolutely different
    """
    dim = tuple(range(0, volume.ndim)) if dim is None else dim
    n_c1 = (volume == label1).sum(dim)
    n_c2 = (volume == label2).sum(dim)
    v_r = torch.minimum(n_c1, n_c2) / (n_c1 + n_c2)
    return v_r


@check_label_arrays(0, 1)
def get_accuracy(pred: [torch.Tensor | np.ndarray], target: [torch.Tensor | np.ndarray],
                 labels: [tuple | list],
                 dims: tuple = None, reduction: str = "mean") -> torch.Tensor:
    """
    Accuracy is computed by dividing True predictions by False predictions
    Args:
        pred: torch.Tensor label array, shape [...]
        target: torch.Tensor label array, shape [...]
        labels: labels on which to compute the accuracy
        dims: (tuple) dimensions along which to reduce the accuracy, by default all of them
        reduction: 'mean', 'none', or 'sum' if should reduce the output
    Returns:
        acc: a torch.Tensor containing accuracy
    """
    assert pred.ndim == target.ndim, "Should have the same number of dimension"
    dims = tuple(range(0, pred.ndim)) if dims is None else dims
    mask = torch.isin(target, torch.Tensor(labels))
    true_preds = ((pred == target) & mask).float()
    if reduction == "mean":
        n_preds = mask.sum(dims)
        acc = true_preds.sum(dims) / (n_preds + 1e-8)
    elif reduction == "none":
        acc = true_preds
    elif reduction == "sum":
        acc = true_preds.sum(dims)
    else:
        raise ValueError(f"Not implemented reduction {reduction}")
    return acc
