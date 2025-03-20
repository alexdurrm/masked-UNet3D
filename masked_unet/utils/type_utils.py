import numpy as np
import torch


def check_label_arrays(*indexes):
    """
    Decorator to check that data given in args[indexes] correspond to an integer subtype
    """

    # FIXME: does not work for kwargs
    def safe_check(function):
        def wrapper(*args, **kwargs):
            for i in indexes:
                if isinstance(args[i], torch.Tensor):
                    assert not torch.is_floating_point(args[i]), \
                        "args[{}] must be of integer subtype, got {}".format(i, args[i].dtype)
                else:
                    assert np.issubdtype(args[i].dtype, np.integer), \
                        "args[{}] must be of integer type subtype, got {}".format(i, args[i].dtype)
            func = function(*args, **kwargs)
            return func

        return wrapper

    return safe_check


def check_proba_arrays(*indexes):
    """
    Decorator to check that data given in args[indexes] correspond to floating values
    """

    def safe_check(function):
        def wrapper(*args, **kwargs):
            for i in indexes:
                if isinstance(args[i], torch.Tensor):
                    assert torch.is_floating_point(args[i]), \
                        "args[{}] must be of floating type subtype, got {}".format(i, args[i].dtype)
                else:
                    assert np.issubdtype(args[i].dtype, np.floating), \
                        "args[{}] must be of floating type subtype, got {}".format(i, args[i].dtype)
            func = function(*args, **kwargs)
            return func

        return wrapper

    return safe_check


def to_numpy_convert(*indexes):
    """
    Convert tensor arrays to numpy
    """

    def safe_convert(function):
        def wrapper(*args, **kwargs):
            args = list(args)
            for i in indexes:
                array = args[i]
                if isinstance(array, torch.Tensor):
                    array = tensor_to_numpy(array)
                assert isinstance(array, np.ndarray), f"args[0] should be ndarray, here {type(args[0])}"
                args[i] = array
            func = function(*args, **kwargs)
            return func

        return wrapper

    return safe_convert


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a tensor into its equivalent numpy ndarray
    Args:
        tensor: tensor to convert as numpy ndarray
    Returns:
        equivalent numpy ndarray
    """
    if torch.is_floating_point(tensor):
        array = tensor.float().numpy()
    else:
        array = tensor.int().numpy()
    return array


def numpy_to_tensor(array: np.ndarray) -> torch.Tensor:
    """
    Convert a numpy ndarray into its equivalent tensor
    Args:
        array: numpy ndarray
    Returns:
        torch Tensor
    """
    if np.issubdtype(array.dtype, np.integer):
        tensor = torch.from_numpy(array.copy()).long()
    else:
        array = array.copy().astype(np.float32)
        tensor = torch.from_numpy(array.copy())
    return tensor
