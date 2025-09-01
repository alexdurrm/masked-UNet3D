from os.path import join, dirname
from sys import getsizeof

from torch import Tensor
from torch.nn import Sequential
from torch.utils.data import Dataset

# internal
from masked_unet.transforms.transform_functions import pad_tensor_sequence
from masked_unet.utils.io_utils import load_dataframe, load_tif


class BaseDataset(Dataset):
    def __init__(self, dataframe, transform=None, target_transform=None, augmentations: list = None,
                 data_col: str = "mother", target_col: str = "daughter", relative_path: str = None,
                 pool_size: int = -1, sorting_metric: str = "losses", **kwargs):
        super().__init__(**kwargs)
        self.df = load_dataframe(dataframe)
        if relative_path:
            if isinstance(relative_path, bool):
                if isinstance(dataframe, str):
                    relative_path = dirname(dataframe)
                else:
                    raise ValueError("Could not find the relative path of the df from pd.DataFrame file")
            self.df[data_col] = self.df[data_col].apply(lambda x: join(relative_path, x))
            if data_col != target_col:
                self.df[target_col] = self.df[target_col].apply(lambda x: join(relative_path, x))
        self.transform = Sequential(*transform) if isinstance(transform, list) else transform
        self.target_transform = Sequential(*target_transform) if isinstance(target_transform,
                                                                            list) else target_transform
        self.augmentations = augmentations
        self.data_col = data_col
        self.target_col = target_col
        # pool setup
        self.pool_size = pool_size if pool_size >= 0 else 0
        self.sample_pool = [self.__getitem__(i % len(self.df), augment=True) for i in range(self.pool_size)]
        self.sorting_metric = sorting_metric

    def __len__(self):
        """
        Returns length of the dataset
        """
        return len(self.df.index) + self.pool_size

    def __str__(self):
        """
        Returns: string description of the object
        """
        out = "===" * 10 + "  DATASET PREVIEW  " + "===" * 10 + "\n"
        out += f"Object size: {getsizeof(self)} bytes\n"
        out += f"Dataframe size: {len(self.df)}\n"
        out += f"Pool size: {self.pool_size}\n"
        out += f"Total dataset size: {self.__len__()}\n"
        out += f"=" * 10 + "\n"
        out += f"SAMPLE DF: \n {self.df.head()}\n"
        out += f"=" * 10 + "\n"
        sample_dict = self.sample_pool[:min(5, len(self.sample_pool))]
        out += f"SAMPLE DICT: \n {sample_dict}\n"
        return out

    def __getitem__(self, idx, augment=True) -> dict:
        """
        Given an index returns a dict containing the data and target corresponding to the given index
        pooling sample is selected by default
        idx: index to look
        augment: If data should be augmented or not
        return: dict containing data, targets and others
        """
        # if we can pick from the dataframe
        if idx < len(self.df.index):
            info = self.df.iloc[idx, :].to_dict()
            data = load_tif(path=info[self.data_col], as_tensor=True)[None]
            targets = load_tif(path=info[self.target_col], as_tensor=True)[None]
            # apply transformations
            if self.transform is not None:
                data = self.transform(data)
            if self.target_transform is not None:
                targets = self.target_transform(targets)
            # optionally augment
            if augment:
                data, targets = self.augment(data, targets)
            out_dict = {"data": data[0], "targets": targets[0], "info": info}
        else:
            # else pick from the sample pool
            idx -= len(self.df.index)
            data = self.sample_pool[idx]["data"]
            targets = self.sample_pool[idx]["targets"]
            info = self.sample_pool[idx]["info"]
            out_dict = {"data": data, "targets": targets, "info": info}
        return out_dict

    def augment(self, *tensors):
        if self.augmentations is not None:
            for i, augm_fn in enumerate(self.augmentations):
                tensors = augm_fn(*tensors)
        return tensors

    def collate_fn(self, batch):
        """
        collate function
        batch: list of dicts from multiple dataloaders
        return merged batch outputs
        """
        # merge information
        info = {}
        for k in batch[0]["info"].keys():
            info[k] = [bd["info"][k] for bd in batch]
        # apply a common padding
        data = pad_tensor_sequence([b["data"] for b in batch])
        targets = pad_tensor_sequence([b["targets"] for b in batch])
        return {"data": data, "targets": targets, "info": info}

    def update_sample_pool(self, out_dict):
        """
        Get the best predicted values and reuse them in the sample pooling
        Args:
            out_dict: dict containing data, targets and other needed values, etc..., in numpy format
        """
        new_pool = [
            {
                "data": out_dict["predictions"][i],
                "targets": out_dict["targets"][i],
                "info": {k: v[i] for k, v in out_dict["info"].items()},
                "metrics": {k: v[i] for k, v in out_dict["metrics"].items()},
            } for i in range(out_dict["predictions"].shape[0])
        ]
        # add the latest prediction to the sample pool
        self.sample_pool += new_pool
        # select only best predictions, list losses
        max_val = out_dict["metrics"][self.sorting_metric].max() + 1
        metric_values = Tensor(
            [sample.get("metrics", {}).get(self.sorting_metric, max_val) for sample in self.sample_pool])
        best_indexes = metric_values.argsort()[:self.pool_size]
        self.sample_pool = [self.sample_pool[i] for i in best_indexes]
