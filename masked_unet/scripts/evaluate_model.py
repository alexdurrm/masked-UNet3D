import argparse
from os.path import dirname

import torch
from torch.cuda import device_count
from torch.nn import DataParallel
from torch.utils.data import DataLoader

# internal
from masked_unet.controller.control_functions import test_dataloader, process_img, evaluate_predictions
from masked_unet.dataset.unetdataset import MaskedUnetDataset, UnetDataset
from masked_unet.losses.metric_modules import Accuracy, VolumeRatio
from masked_unet.transforms.transform_functions import label_defragmentation, majority_pool
from masked_unet.transforms.transform_modules import RandomFlip, Random3DScaling, RandomPadding, Random3DRotation, \
    ROICropper, \
    MyPadding, RandomLabelSwap
from masked_unet.utils.io_utils import load_model
from masked_unet.utils.voxels_utils import proba_to_label


def clean_predictions(tensor):
    """ Apply a majority filter then a label defragmentation"""
    mask = tensor != 0
    out = majority_pool(tensor[None, None, ...], kernel_size=3, ignore_label=0)[0, 0] * mask
    try:
        out = label_defragmentation(out, label_1=1, label_2=2)
    except AssertionError:
        pass
    return out


def get_devices(devices: str | list[str] | None = None) -> list[torch.device]:
    if devices is None:
        print("No device given, selecting all available devices")
        devices = [torch.device(i) for i in range(device_count())]
    elif isinstance(devices, str):
        devices = [devices]
    print("Playing on devices {}".format(devices))
    return devices


def get_dataset(dataset: str, no_targets: bool,
                random_label_swap: bool, random_rotate: bool, random_mirror: bool,
                random_rescale: tuple[float], random_padding: tuple[int], use_mask: bool):
    transform = [ROICropper(bg_label=0, dims=(-1, -2, -3))]
    target_transform = [ROICropper(bg_label=0, dims=(-1, -2, -3))]
    augmentations = []
    if random_label_swap:
        target_transform.append(RandomLabelSwap(label1=1, label2=2, p_swap=0.5))
    if random_mirror:
        augmentations.append(RandomFlip(dims=(-1, -2, -3)))
    if random_rescale:
        pad = (int(1 / random_rescale[1]),) * 6
        augmentations.append(MyPadding(pad_label=0, pad=pad))
        augmentations.append(Random3DScaling(min_scale=random_rescale[0], max_scale=random_rescale[1], reshape=True))
    if random_rotate:
        augmentations.append(Random3DRotation())
    augmentations.append(ROICropper(bg_label=0, dims=(-1, -2, -3)))
    if random_padding:
        augmentations.append(
            RandomPadding(min_pad=random_padding[0], max_pad=random_padding[1], pad_label=0))
    target_col = "mother" if no_targets else "daughter"
    dataset_cls = MaskedUnetDataset if use_mask else UnetDataset
    return dataset_cls(dataframe=dataset, transform=transform, target_transform=target_transform,
                       augmentations=augmentations, target_col=target_col)


def mask_post_process_fn(y_hat: torch.Tensor):
    return (proba_to_label(y_hat[..., 1:, :, :, :], dim=-4) + 1) * y_hat[..., 0, :, :, :].bool()


def post_process_fn(y_hat: torch.Tensor):
    return proba_to_label(y_hat, dim=-4)


def main(model, dataset, output_dir,
         random_label_swap=False, random_rotate=False, random_mirror=False,
         random_rescale=None, random_padding=None, use_mask=True,
         no_targets=False, clean_preds=False, devices=None):
    # 1. Defines running devices
    devices = get_devices(devices)
    # 2. Load model
    print("Loading model")
    if isinstance(model, str):
        model = load_model(model, device=devices[0])
    else:
        model = model.to(devices[0])
    if len(devices) > 1:
        model = DataParallel(model, device_ids=devices, output_device=devices[0])

    # 3. Defines dataset
    dataset = get_dataset(dataset=dataset, no_targets=no_targets, random_label_swap=random_label_swap,
                          random_rotate=random_rotate, random_mirror=random_mirror,
                          random_rescale=random_rescale, random_padding=random_padding, use_mask=use_mask)
    # 4. Defines dataloader
    dataloader = DataLoader(dataset=dataset, batch_size=len(devices), shuffle=False,
                            num_workers=len(devices), collate_fn=dataset.collate_fn,
                            pin_memory=False, drop_last=False, persistent_workers=False)

    # 5. Perform inferences
    print("Predicting")
    df, df_pth = test_dataloader(model, dataloader=dataloader, output_dir=output_dir,
                                 analyse_fn=None, post_process_fn=None, device=devices[0])
    # Save as label image
    process_fn = mask_post_process_fn if use_mask else post_process_fn
    if "pred_label" not in df.columns.values:
        print("Labelling")
        df = process_img(df, process_fn=process_fn, output_dir=dirname(df_pth),
                         col_output="pred_label", col_kwargs={"y_hat": "pred"})
        df.to_csv(df_pth, index=False)

    # Compute metrics
    if "pred_accuracy" not in df.columns.values:
        print("Compute Metrics")
        if not no_targets:
            df = evaluate_predictions(df, metric_fn=Accuracy(labels=(1, 2), dims=(-1, -2, -3)),
                                      col_output="pred_accuracy",
                                      col_kwargs={"y_hat": "pred_label", "y": "targets"})
        df = evaluate_predictions(df, metric_fn=VolumeRatio(label1=1, label2=2, dims=(-1, -2, -3)),
                                  col_output="pred_vr", col_kwargs={"tensor": "pred_label"})
        df.to_csv(df_pth, index=False)

    # 6. Optionally clean predictions
    if clean_preds:
        # 1. clean
        print("Cleaning predictions")
        df = process_img(df, process_fn=clean_predictions, output_dir=dirname(df_pth), col_output="clean_pred",
                         col_kwargs={"tensor": "pred_label"})
        if "clean_pred_accuracy" not in df.columns.values:
            print("Compute Metrics")
            if not no_targets:
                df = evaluate_predictions(df, metric_fn=Accuracy(labels=(1, 2), dims=(-1, -2, -3)),
                                          col_output="clean_pred_accuracy",
                                          col_kwargs={"y_hat": "clean_pred", "y": "targets"})
            df = evaluate_predictions(df, metric_fn=VolumeRatio(label1=1, label2=2, dims=(-1, -2, -3)),
                                      col_output="clean_pred_vr",
                                      col_kwargs={"tensor": "clean_pred"})
            df.to_csv(df_pth, index=False)
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate the given (masked-)UNet model.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("model", type=str, help="Path to the saved .pt model.")
    parser.add_argument("dataset", type=str, help="Dataset on which to evaluate the model.")
    parser.add_argument("--use_mask", action="store_true", default=False,
                        help="Set if should use the masked-UNet instead of the UNet.")

    # DL options to have random transformations
    group1 = parser.add_argument_group('Transformations', "Optional transformations to use during inference")
    group1.add_argument("--random_label_swap", default=False, action="store_true",
                        help="If the dataloader should randomly swap the target labels.")
    group1.add_argument("--random_rotation", default=False, action="store_true",
                        help="If the dataloader should randomly rotate the data.")
    group1.add_argument("--random_flipping", default=False, action="store_true",
                        help="If the dataloader should randomly flip the data along one dimension.")
    group1.add_argument("--random_scaling", default=None, type=float, nargs=2, metavar=("Min", "Max"),
                        help="If the dataset should randomly rescale the data, indicate a tuple with min and max "
                             "scaling factors.")
    group1.add_argument("--random_padding", default=None, type=int, nargs=2, metavar=("Min", "Max"),
                        help="If the dataset should randomly pad the data, indicate a tuple with min and max paddings.")

    # Output options
    group2 = parser.add_argument_group('Options', "Optional arguments for inference and outputs")
    group2.add_argument("--no_targets", default=False, action="store_true",
                        help="Apply inference but does no compute accuracy between predictions and targets, use it when no target is available.")
    group2.add_argument("--clean_preds", default=False, action="store_true",
                        help="Applies a custom pipeline to clean the predicted outputs such that if there are more "
                             "than 2 connected components removes the smaller ones.")
    group2.add_argument("--devices", default=None, nargs="+",
                        help="Device on which to make inference, default takes available space, can be 'cpu', "
                             "or 'cuda:X' to indicate the X's gpu. ex: 'cuda:0 cuda:1' ")
    group2.add_argument("--output_dir", type=str, default="TestPreds",
                        help="Optional, the directory where to save the predicted outputs.")
    args = parser.parse_args()

    main(model=args.model, dataset=args.dataset, output_dir=args.output_dir,
         random_label_swap=args.random_label_swap, random_rotate=args.random_rotation,
         random_mirror=args.random_flipping, random_rescale=args.random_scaling, random_padding=args.random_padding,
         use_mask=args.use_mask, no_targets=args.no_targets, clean_preds=args.clean_preds, devices=args.devices)
