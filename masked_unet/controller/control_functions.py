from os.path import join, abspath
import pandas as pd
import torch
from ray import tune
from ray.tune import CLIReporter
from ray.tune.schedulers import ASHAScheduler
from torch.cuda import device_count
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import ExponentialLR, OneCycleLR
from masked_unet.utils.io_utils import save_tif, load_tif
from masked_unet.utils.logging_utils import save_batch

OPTIMIZERS = {"adam": Adam, "sgd": SGD}
SAMPLING_SPACES = {"loguniform": tune.loguniform, "uniform": tune.uniform,
                   "choice": tune.choice, "sample_form": tune.sample_from}
########################################################################
#
#                      Testing functions
#
########################################################################


def test_dataloader(model, dataloader, output_dir, analyse_fn=None, post_process_fn=None, device="cpu") -> tuple[
    pd.DataFrame, str]:
    """
    Function used to make predictions from dataloader, save them and optionally analyse them
    Args:
        model: Torch module used for inference
        dataloader: torch.utils.data.DataLoader used to load data into model
        output_dir: Directory where to save the prediction results
        analyse_fn: (optional) function that takes batch as input and return dict of metrics
        device: device where to push the data
    Returns:
        pd.DataFrame containing information about the test
    """
    df_out = pd.DataFrame()
    for batch in dataloader:
        df = test_batch(model, batch, output_dir, analyse_fn, post_process_fn, device=device)
        # append results to output df
        df_out = pd.concat([df_out, df], ignore_index=True)
    df_pth = join(output_dir, "test.csv")
    df_out.to_csv(df_pth, index=False)
    return df_out, df_pth


def test_batch(model, batch, output_dir=None, analyse_fn=None, post_process_fn=None, device: str = "cpu"):
    """
    Function used to make predictions from dataloader, save them and optionally analyse them
    Args:
        model: Torch module used for inference
        output_dir: Directory where to save the prediction results
        analyse_fn: (optional) function that takes batch as input and return dict of metrics
        device: device where to push the data
        return batch_out: (bool) if should return the output batch also
    Returns:
        pd.DataFrame containing information about the test
        and optionally the batch dict containing info and tensors "data", "targets", and "prediction"
    """
    df_out = pd.DataFrame(batch["info"])
    batch_out = single_batch_inference(model, batch, post_process_fn, device=device)
    # optionally save
    if output_dir:
        dict_paths = save_batch(batch_out, output_dir)
        df_out.loc[:, dict_paths.keys()] = dict_paths.values()
    # optionally get analyses
    if analyse_fn:
        metrics = analyse_fn(batch_out)
        df_out.loc[:, metrics.keys()] = metrics.values()
    return df_out

########################################################################
#
#                          Inference Utilities
#
########################################################################


def single_batch_inference(model, batch, post_process_fn=None, device: str = "cpu"):
    """
    Given a model and a batch dict return a batch output from a single inference
    Args:
        model: Torch module used for inference
        batch: dict containing "data", "targets", and "info"
        post_process_fn: function to optionally apply after inference
        device: On which device to push the data
    Returns:
        batch dict containing "prediction", "data", "targets", and "info"
    """
    X = batch["data"]
    yhat = model(X.to(device))
    if post_process_fn is not None:
        y = batch["targets"].to(device)
        yhat, *regY = post_process_fn(yhat, y)
        if regY is []:
            batch["targets"] = y.detach().cpu()
        else:
            batch["targets"] = regY.detach().cpu()
    batch["prediction"] = yhat.detach().cpu()
    return batch


#################################################################################
#                                                                               #
#                                   EVALUATION                                  #
#               functions to extract metrics from predictions datasets          #
#                                                                               #
#################################################################################

def evaluate_predictions(df, metric_fn, col_output: str, col_kwargs: dict):
    """
    Given a dataframe, compute metric from given columns and save their output at indicated position,
    store their path in df
    Args:
        df: Input dataframe
        metric_fn: function that takes image(s) as input and return a metric
        col_output: df column where to save the output path
        col_kwargs: dictionary K:V where K is the name of the parameters in process function
                    and V is the name of the column
    Returns:
        DataFrame with the metric values
    """
    df_out = df.copy()
    for idx, df_row in df_out.iterrows():
        fn_kwargs = {k: load_tif(df_row[v], as_tensor=True) for k, v in col_kwargs.items()}
        df_out.loc[idx, col_output] = metric_fn(**fn_kwargs).item()
    return df_out


def process_img(df, process_fn, output_dir: str, col_output: str, col_kwargs: dict):
    """
    Given a dataframe, process image(s) at given columns and save their output at indicated position,
    store their path in df
    Args:
        df: Input dataframe
        process_fn: function that takes image(s) as input and return a processed output image
        output_dir: directory where to save the processed images
        col_output: df column where to save the output path
        col_kwargs: dictionary K:V where K is the name of the parameters in process function
                    and V is the name of the column
    Returns:
        DataFrame with the path of the processed image
    """
    df_out = df.copy()
    for idx, df_row in df_out.iterrows():
        fn_kwargs = {k: load_tif(df_row[v], as_tensor=True) for k, v in col_kwargs.items()}
        img_out = process_fn(**fn_kwargs)
        try:
            suffix = df_row["division_key"].rsplit(".", maxsplit=1)[0]
        except KeyError:
            suffix = idx
        out_path = join(output_dir, suffix + "_" + col_output + ".tif")
        out_path = save_tif(img_out, out_path)
        df_out.loc[idx, col_output] = abspath(out_path)
    return df_out


def get_devices(devices: str | list[str | torch.device] | torch.device | None = None) -> list[torch.device]:
    """ Get available devices if none is given """
    # 1. If None is given loads everything
    devices = list(range(device_count())) if devices is None else devices
    # 2. List devices as a list
    devices = [devices] if not isinstance(devices, list) else devices
    # 3. if no gpus are selected get "cpu"
    devices = ["cpu"] if len(devices) == 0 else devices
    # 4. ensure to return torch.device
    devices = [torch.device(d) for d in devices]
    print("Playing on devices: {}".format(*devices))
    return devices


def get_fine_tuning_config(config: dict) -> dict:
    """

    Args:
        config:
    Returns:
        tuning parameter space as a dict
    """
    out_dict = {}
    for name_param, param_space in config.items():
        cls = param_space.pop("cls")
        out_dict[name_param] = SAMPLING_SPACES[cls](**param_space)
    return out_dict


def get_reporter(config: dict = None):
    if config is None:
        reporter = CLIReporter(metric_columns=["loss", "accuracy"])
    else:
        raise NotImplementedError("Not ready to take this config: {}".format(config))
    return reporter


def get_optimizer(config: dict, model):
    """
    General function used to retrieve an optimizer from config dict
    Args:
        model: Module which parameters will be updated
        config: dict containing the model parameters
    Returns:
        An optimizer
    """
    if config is None:
        return None
    cls = config.pop("cls").lower()
    optimizer = OPTIMIZERS[cls](params=model.parameters(), **config)
    return optimizer


def get_scheduler(config: dict, optimizer):
    """
    General function used to retrieve a scheduler from a config dict
    Args:
        optimizer: optimizer needed for scheduler
        config: dict containing the scheduler parameters
    Returns:
        A scheduler
    """
    if config is None:
        return None
    cls = config.pop("cls").lower()
    if cls == "exponentiallr":
        scheduler = ExponentialLR(optimizer=optimizer, **config)
    elif cls == "onecyclelr":
        scheduler = OneCycleLR(optimizer=optimizer, **config)
    else:
        raise NotImplemented(f'Unknown class {cls}')
    return scheduler


def get_tuning_scheduler(config: dict):
    """
    General function to retrieve a tuning scheduler from a configuration dict
    Args:
        config: dict containing information about the tuning scheduler
    Returns:
        tuning scheduler
    """
    if config is None:
        return None
    cls = config.pop("cls").lower()
    if cls == "ashascheduler":
        scheduler = ASHAScheduler(**config)
    else:
        raise NotImplemented(f'Unknown class {cls}')
    return scheduler
