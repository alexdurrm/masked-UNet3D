import torch
from torch.nn import Module

# internal
from masked_unet.losses.losses import SwappedLabelsLoss
from masked_unet.losses.metric_functions import get_accuracy, volume_ratio
from masked_unet.utils.voxels_utils import proba_to_label


##########################################################################
#                                                                        #
#                             Accuracy metric                            #
#                                                                        #
##########################################################################


class Accuracy(Module):
    def __init__(self, labels, dims=(-1, -2, -3), reduction="mean", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.labels = torch.Tensor(labels)
        self.dims = dims
        self.reduction = reduction

    def forward(self, y_hat, y):
        dim = len(self.dims) + 1
        y_hat_label = proba_to_label(y_hat, dim=-dim) if torch.is_floating_point(y_hat) else y_hat
        y_label = proba_to_label(y, dim=-dim) if torch.is_floating_point(y) else y
        return get_accuracy(y_hat_label, y_label, self.labels.to(y_label.device), self.dims, self.reduction)


##########################################################################
#                                                                        #
#                           Volume-ratio metric                          #
#                                                                        #
##########################################################################


class VolumeRatio(Module):
    """ Metric to compute the volume-ratio between two labels """

    def __init__(self, label1: int, label2: int, dims: [int | tuple], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.label1 = label1
        self.label2 = label2
        self.dims = dims

    def forward(self, tensor):
        return volume_ratio(tensor, self.label1, self.label2, self.dims)




##################################################
#                                                #
#               List of Metrics                  #
#                                                #
##################################################


METRICS = {
    "accuracy": Accuracy,
    "volumeratio": VolumeRatio,
    "swappedlabelsloss": SwappedLabelsLoss,
}


def get_metric(config: dict):
    """
    General function used to retrieve a metric function from config dict
    Args:
        config: dict containing metric information
    Returns:
        metric instance
    """
    if config is None:
        return None
    cls = config.pop("cls").lower()
    if config.get("loss_fn"):
        sub_metric = get_metric(config.pop("loss_fn"))
        metric = METRICS[cls](loss_fn=sub_metric, **config)
    else:
        metric = METRICS[cls](**config)
    return metric


def get_metrics(config: [list | dict]):
    """
    General function used to retrieve metrics from a config
    Args:
        config: list or dict containing metrics information
    Returns:
        dict of metrics
    """
    if config is None:
        return None
    configs = config if isinstance(config, list) else [config]
    out = {}
    for i, conf in enumerate(configs):
        name = conf.pop("name", f"metric_{i}")
        out[name] = get_metric(conf)
    return out
