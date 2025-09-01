import os
import shutil
from os.path import splitext

import numpy as np
import torch
import yaml
# internal
from masked_unet.utils.type_utils import numpy_to_tensor, to_numpy_convert
from pandas import read_csv, DataFrame
from tifffile import imread, imwrite
from torch.nn import DataParallel, Module


#####################################
#          SAVING FUNCTIONS		    #
#####################################


def makedirs(path: str, override: bool = False) -> str:
    """
    Create a dir if does not exist and return the path
    path: the string path of the directory to create
    return string path
    """
    if not os.path.exists(path):
        os.makedirs(path)
    elif override:
        shutil.rmtree(path)
        os.makedirs(path)
    return path



def save_text(text, out_path: str) -> str:
    """
    Saves text at the given path
    Args:
        text: text to save in a text file
        out_path: path where to save the .txt file
    Returns:
        Path to the saved text file
    """
    out_path = splitext(out_path)[0] + ".txt"
    with open(out_path, "w+") as f:
        f.write(str(text))
    return out_path


def save_yaml(data, out_path: str) -> str:
    """
    Save the given data dictionary into a yaml file
    Args:
        data: nested dictionary
        out_path: path where to dump the .yaml file
    Returns:
        Path to the .yaml saved file
    """
    out_path = splitext(out_path)[0] + ".yaml"
    with open(out_path, 'w') as outfile:
        yaml.dump(data, outfile, default_flow_style=False)
    return out_path


@to_numpy_convert(0)
def save_tif(data: [np.ndarray | torch.Tensor], out_path: str) -> str:
    """
    Given a tensor, save it, can be multiple shapes of tensor
    Args:
        data: torch.Tensor, of shape [(t,)(c,)(d,) h,w] containing floating value or integer
        out_path: string, path where to save the tensor as tif image
    Returns:
        path to the saved image
    """
    assert 2 <= data.ndim <= 5, "Expected tensor to be from 2D(2D labels) to 5D(3D+channels+temps)"
    out_path = splitext(out_path)[0] + ".tif"
    if np.issubdtype(data.dtype, np.floating):
        imwrite(out_path, data.astype(np.float32),
                metadata={'axes': "TZCYX"[-data.ndim:]},
                imagej=True)
    else:
        imwrite(out_path, data.astype(np.uint8),
                metadata={'axes': "TZYX"[-data.ndim:]},
                imagej=True)
    return out_path


def save_model(model: [DataParallel | Module], out_path: str) -> str:
    """
    Save the model at the given path
    Args:
        model: torch module to save
        out_path: path where to save the pickle file of the model
    Returns:
        real path where is saved the model (can change if ext was not '.pt')
    """
    out_path = splitext(out_path)[0] + ".pt"
    if isinstance(model, DataParallel):
        torch.save(model.module, out_path)
    else:
        torch.save(model, out_path)
    return out_path


def save_checkpoint(checkpoint: dict, out_path: str) -> str:
    """
    Saves the given checkpoint at the given path
    Args:
        checkpoint: dict containing torch data
        out_path: where to save the checkpoint
    Returns:
        return path where is actually saved the checkpoint (can change if ext was not '.ckpt')
    """
    out_path = splitext(out_path)[0] + ".ckpt"
    torch.save(checkpoint, out_path)
    return out_path


#####################################
#          LOADING FUNCTIONS		#
#####################################

def load_tif(path: str, as_tensor: bool = False) -> [torch.Tensor | np.ndarray]:
    """
    Given a path to a .tif file, load it as numpy nd array or as torch.Tensor
    Args:
        path: path to the file to load
        as_tensor: indicate if should be loaded as tensor or numpy array
    Returns:
        array or tensor
    """
    out = imread(path)
    if as_tensor:
        out = numpy_to_tensor(out)
    return out


def load_yaml(yaml_path: str) -> dict:
    """
    Loads a yaml file and return its data
    Args:
        yaml_path: string path to the yaml file
    Returns:
        nested dict data
    """
    with open(yaml_path, 'r') as stream:
        data = yaml.safe_load(stream)
    return data


def load_model(model: str | Module | DataParallel, device: str = "cpu") -> Module:
    """
    Loads a pytorch model on the specified device
    Args:
        model: path where is saved the pickle file, or optionally a model
        device: on which device to load the model
    Returns:
        torch module of the model
    """
    if isinstance(model, str):
        model = torch.load(model, map_location=device, weights_only=False)
    if isinstance(model, DataParallel):
        model = model.module
    return model.to(device)


def load_checkpoint(checkpoint_path: str):
    """
    Given a checkpoint path for a pickle object load this checkpoint
    Args:
        checkpoint_path: path to the pickle object
    Returns:
        checkpoint dict object
    """
    return torch.load(checkpoint_path, weights_only=True)


def load_dataframe(df: [str | DataFrame]) -> DataFrame:
    """
    Given a string or a dataframe return the dataframe with its index reset
    Args:
        df: inout dataframe or its path
    Returns:
        pandas dataframe
    """
    if isinstance(df, str):
        df = read_csv(df, sep="\t") if splitext(df)[-1] == "tsv" else read_csv(df)
    else:
        assert isinstance(df, DataFrame), "dataframe parameter should either be a str path or a pd.DataFrame"
    return df.copy()
