from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from masked_unet.controller.trainer import Trainer
from masked_unet.dataset.unetdataset import MaskedUnetDataset, UnetDataset
from masked_unet.losses.losses import UnetLoss, SwappedLabelsLoss
from masked_unet.losses.metric_modules import Accuracy
from masked_unet.model.Unet3D import UNet3D, MaskedUNet3D
from masked_unet.transforms.transform_modules import Random3DRotation, MyPadding, Random3DScaling, ROICropper, \
    RandomLabelSwap, \
    RandomFlip
from masked_unet.utils.io_utils import save_tif
from masked_unet.utils.voxels_utils import post_process
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader


def get_dataset(dataset: str, use_mask: bool, random_label_swap: bool, random_rotate: bool, random_mirror: bool,
                random_rescale: tuple[float]):
    # prepare dataset transformations and augmentations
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
    # get dataset
    dataset_cls = MaskedUnetDataset if use_mask else UnetDataset
    dataset = dataset_cls(dataframe=dataset, transform=transform, target_transform=target_transform,
                          augmentations=augmentations)
    return dataset


def get_model(f_maps, num_levels, num_groups, translation_invariance):
    channels = 2
    if translation_invariance:
        model = MaskedUNet3D(in_channels=channels + 1, out_channels=channels + 1,
                                  f_maps=f_maps, num_groups=num_groups, num_levels=num_levels)
    else:
        model = UNet3D(in_channels=channels, out_channels=channels, final_sigmoid=False, f_maps=f_maps,
                       layer_order='gcr',
                       num_groups=num_groups, num_levels=num_levels, is_segmentation=False, conv_padding="same",
                       conv_padding_mode="zeros", mask_usage="none", mask_layer=-1)
    return model


def main(train_set, validation_set, batch_size: int, iterations: int, iter_type: str, lr: float, gamma_scheduler: float,
         devices: list[str], f_maps: int, num_levels: int, num_groups: int,
         val_every: int, ckpt_every: int, sample_every: int,
         translation_invariance: bool, label_invariance: bool, symmetry_invariance: bool, rotation_invariance: bool,
         scale_invariance: tuple[float],
         resume_from: str, load_optimizer: bool, load_scheduler: bool):
    """ Train a UNet or maskedUnet """
    # get model and optimizers
    model = get_model(f_maps=f_maps, num_levels=num_levels, num_groups=num_groups,
                      translation_invariance=translation_invariance)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ExponentialLR(optimizer, gamma_scheduler)
    # get dataloaders
    ds_train = get_dataset(dataset=train_set, use_mask=translation_invariance, random_label_swap=label_invariance,
                           random_rotate=rotation_invariance, random_mirror=symmetry_invariance,
                           random_rescale=scale_invariance)
    ds_val = get_dataset(validation_set, use_mask=translation_invariance, random_label_swap=label_invariance,
                         random_rotate=rotation_invariance, random_mirror=symmetry_invariance,
                         random_rescale=scale_invariance)

    dl_train = DataLoader(ds_train, collate_fn=ds_train.collate_fn, batch_size=batch_size, num_workers=batch_size//4,
                          shuffle=True, pin_memory=True, prefetch_factor=2,
                          persistent_workers=True, drop_last=True)
    dl_val = DataLoader(ds_val, collate_fn=ds_val.collate_fn, batch_size=batch_size, num_workers=batch_size//4,
                        shuffle=True, pin_memory=True, prefetch_factor=2,
                        persistent_workers=True, drop_last=True)

    # get loss and metrics
    channels = [1, 2] if translation_invariance else None
    loss_fn = UnetLoss(0, label_mask=0, interest_channels=channels, swap_labels=[1, 2])

    metric_fn = SwappedLabelsLoss(Accuracy(labels=[1, 2], dims=(-1, -2, -3)), swp_labels=[1, 2], choose_min=False)
    metrics_dict = {"SwapAccuracy": metric_fn}

    sample_batch = next(iter(dl_train))
    save_tif(sample_batch["data"][0], out_path="sample_data.tif")
    save_tif(sample_batch["targets"][0], out_path="sample_target.tif")

    # construct trainer and train
    trainer = Trainer(model=model, optimizer=optimizer, lr_scheduler=scheduler,
                      dataloader_train=dl_train, dataloader_val=dl_val,
                      loss_fn=loss_fn, metrics_fn=metrics_dict, devices=devices, post_process_fn=post_process)
    if resume_from is not None:
        trainer.load_checkpoint(path=resume_from, load_optimizer=load_optimizer, load_scheduler=load_scheduler)
    trainer.train(n_iter=iterations, iter_type=iter_type, val_every=val_every,
                  ckpt_every=ckpt_every, sample_every=sample_every)


if __name__ == "__main__":
    parser = ArgumentParser(prog="Train-UNet", description="Script to launch a UNet or masked-UNet training",
                            formatter_class=ArgumentDefaultsHelpFormatter)

    group_trainer = parser.add_argument_group(title="Training parameters", description="Training parameters.")
    group_trainer.add_argument("train_set", help="Dataset on which to train the model, "
                                                 "must contain columns 'division_key', 'mother', and 'daughter'.")
    group_trainer.add_argument("validation_set", help="Dataset on which to validate the model, "
                                                      "must contain columns 'division_key', 'mother', and 'daughter'.")
    group_trainer.add_argument("iterations", type=int, help="Number of steps/epochs on which to train the model")
    group_trainer.add_argument("--iter_type", choices=["step", "epoch"], default="epoch",
                               help="Kind of value used to increment iteration, step or epoch. \n"
                                    "If 'step' performs one training step then one validation step. \n"
                                    "If 'epoch' perform one training epoch then one validation epoch.")
    group_trainer.add_argument("--batch_size", type=int, default=16, help="Number of samples per batch")

    group_trainer.add_argument("--lr", default=2e-3, type=float, help="Starting learning rate")
    group_trainer.add_argument("--gamma_scheduler", default=0.9999, type=float,
                               help="Gamma parameter of the exponential LR scheduler")
    group_trainer.add_argument("--devices", default=None, nargs="+",
                               help="Device on which to make inference, default takes available space, "
                                    "can be 'cpu', or 'cuda:X' to indicate the X's gpu. ex: 'cuda:0 cuda:1'")

    # model parameters
    group_model = parser.add_argument_group(title="Model parameters", description="Network architecture parameters.")
    group_model.add_argument("--f_maps", default=16, type=int, help="Number of channels after operations of the first level, double at every level.")
    group_model.add_argument("--num_levels", default=5, type=int, help="Number of UNet levels.")
    group_model.add_argument("--num_groups", default=16, type=int, help="Number of groups in group normalization layer.")

    # logs
    group_logs = parser.add_argument_group(title="Logs", description="Frequencies at which to log during training.")
    group_logs.add_argument("--val_every", type=int, default=1,
                            help="Indicates the number of iterations at which to perform a validation")
    group_logs.add_argument("--ckpt_every", type=int, default=1,
                            help="Indicates the number of iterations at which to perform a checkpoint of the training")
    group_logs.add_argument("--sample_every", type=int, default=-1,
                            help="Indicates the number of iterations at which to save a prediction batch sample")

    # Transformation invariance
    group_inv = parser.add_argument_group(title="Invariances",
                                          description="Optional transformation invariance required for the model")
    group_inv.add_argument("--label_invariance", default=False, action="store_true",
                           help="If set, loss and accuracy are computed to be independent from the daughter labels ordering")
    group_inv.add_argument("--translation_invariance", default=False, action="store_true",
                           help="If set, uses a masked-UNet to remove the UNet's padding and translation invariance.")
    group_inv.add_argument("--symmetry_invariance", default=False, action="store_true",
                           help="If set, symmetry augmentation is added during the training by randomly flipping "
                                "batches along XYZ axes.")
    group_inv.add_argument("--rotation_invariance", default=False, action="store_true",
                           help="If set, rotation augmentation is added during the training by randomly rotating "
                                "batches.")
    group_inv.add_argument("--scale_invariance", default=None, nargs=2, metavar=("min", "max"), type=float,
                           help="If set, scaling augmentation is added by randomly rescaling the data by factors "
                                "given in input range")

    # Resuming properties
    group_resume = parser.add_argument_group(title="Resume training",
                                             description="Options to resume the training from a checkpoints file")
    group_resume.add_argument("--resume_from", type=str, default=None,
                              help="Path to the checkpoint file")
    group_resume.add_argument("--load_optimizer", action="store_true", default=False,
                              help="If should load an optimizer")
    group_resume.add_argument("--load_scheduler", action="store_true", default=False,
                              help="If should load the scheduler")

    args = parser.parse_args()
    print(args)
    main(args.train_set, args.validation_set, args.batch_size, iterations=args.iterations, iter_type=args.iter_type,
         lr=args.lr, gamma_scheduler=args.gamma_scheduler, devices=args.devices, f_maps=args.f_maps,
         num_levels=args.num_levels, num_groups=args.num_groups,
         val_every=args.val_every, ckpt_every=args.ckpt_every, sample_every=args.sample_every,
         translation_invariance=args.translation_invariance, label_invariance=args.label_invariance,
         symmetry_invariance=args.symmetry_invariance, rotation_invariance=args.rotation_invariance,
         scale_invariance=args.scale_invariance,
         resume_from=args.resume_from, load_optimizer=args.load_optimizer, load_scheduler=args.load_scheduler)
