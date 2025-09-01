from torch import cat
from torch.utils.data import DataLoader

# internal
from masked_unet.dataset.base_dataset import BaseDataset
from masked_unet.scripts.dataset_operations import RandomCentroidDiv
from masked_unet.transforms.transform_functions import add_gaussian_noise, get_label_mask
from masked_unet.transforms.transform_modules import get_transforms
from masked_unet.utils.voxels_utils import one_hot


class UnetDataset(BaseDataset):
    def __init__(self, dataframe, n_channel_data: int = -1, std_noise: float = 0, **kwargs):
        super().__init__(dataframe=dataframe, **kwargs)
        self.n_channel_data = n_channel_data
        self.std_noise = std_noise

    def collate_fn(self, batch):
        """
        Args:
            batch: list of dicts from multiple dataloaders
        Returns:

        """
        out_dict = super().collate_fn(batch)
        # add transformation that is not applicable before padding
        data = one_hot(out_dict["data"], num_classes=self.n_channel_data, dim=1)
        if self.std_noise > 0:
            data = add_gaussian_noise(data, std=self.std_noise)
        out_dict["data"] = data
        return out_dict


class MaskedUnetDataset(UnetDataset):
    def __init__(self, dataframe, bg_label: int = 0, invert: bool = True, **kwargs):
        super().__init__(dataframe, **kwargs)
        self.bg_label = bg_label
        self.invert = invert

    def collate_fn(self, batch):
        out_dict = super().collate_fn(batch)
        mask = get_label_mask(out_dict["targets"], mask_labels=self.bg_label, invert=self.invert, dim=1)[:, None]
        out_dict["data"] = cat([mask, out_dict["data"]], dim=1)
        return out_dict


class UnetBinaryPredDataset(BaseDataset):
    """ Dataset giving input data repeated twice (so 1st channel is mask, 2nd is data)
    and target data as original with values 0,1,2 so it can be used with MaskedLabelLoss"""

    def __init__(self, dataframe, std_noise: float = 0, **kwargs):
        super().__init__(dataframe=dataframe, **kwargs)
        self.std_noise = std_noise

    def collate_fn(self, batch):
        out_dict = super().collate_fn(batch)
        data = out_dict["data"][:, None, ...].float()
        if self.std_noise > 0:
            data = add_gaussian_noise(data, std=self.std_noise)
        out_dict["data"] = data
        return out_dict


class MaskedUnetBinaryPredDataset(UnetBinaryPredDataset):
    def __init__(self, dataframe, bg_label: int = 0, invert: bool = True, **kwargs):
        super().__init__(dataframe, **kwargs)
        self.bg_label = bg_label
        self.invert = invert

    def collate_fn(self, batch):
        out_dict = super().collate_fn(batch)
        mask = get_label_mask(out_dict["targets"], mask_labels=self.bg_label, invert=self.invert, dim=1)[:, None]
        out_dict["data"] = cat([mask, out_dict["data"]], dim=-4)  # add mask as 1st channel
        return out_dict


class RandomDivMaskedUnetDataset(MaskedUnetDataset):
    def __init__(self, division_rule=None, **kwargs):
        """ Randomly divide """
        division_rule = RandomCentroidDiv(mother_label=1) if division_rule is None else division_rule
        target_transform = kwargs.pop("target_transform", [])
        target_transform = target_transform.append(division_rule)
        kwargs["target_transform"] = target_transform
        kwargs["target_col"] = kwargs.get("data_col", "mother")
        super().__init__(**kwargs)


DATASETS = {
    "unetdataset": UnetDataset,
    "maskedunetdataset": MaskedUnetDataset,
    "unetbinarypreddataset": UnetBinaryPredDataset,
    "maskedunetbinarypreddataset": MaskedUnetBinaryPredDataset,
    "randomdivmaskedunetdataset": RandomDivMaskedUnetDataset
}


def get_data(config, dataframe=None):
    """
    General function used to retrieve a dataset from a config dict
    Args:
        config: dict containing the dataset configuration
        dataframe: (optional) str or pd.DataFrame to use in the dataset
    Returns:
        Dataset Module or Dataloader or None
    """
    if config is None:
        return None
    if dataframe is not None:
        config["dataframe"] = dataframe
    # 1. first get transformations
    augmentations = get_transforms(config.pop("augmentations", None))
    transform = get_transforms(config.pop("transform", None))
    target_transform = get_transforms(config.pop("target_transform", None))
    dataloader_conf = config.pop("dataloader", None)
    # 2. then get dataset
    cls = config.pop("cls").lower()
    print(config)
    dataset = DATASETS[cls](**config, augmentations=augmentations,
                            transform=transform, target_transform=target_transform)
    # 3. optionally get dataloader
    if dataloader_conf is None:
        return dataset
    else:
        return get_dataloader(config=dataloader_conf, dataset=dataset)


def get_dataloader(config, dataset):
    """
    General function to retrieve a dataloader from a config dict
    Args:
        config: dict containing the dataloader configuration
        dataset: pd.DataFrame for this dataloader
    Returns:
        Dataloader
    """
    return DataLoader(dataset, collate_fn=dataset.collate_fn, **config)
