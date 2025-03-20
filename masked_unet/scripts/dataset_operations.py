import argparse
import sys
from abc import abstractmethod
from os.path import join, split, splitext, abspath

import pandas as pd
import torch
from masked_unet.synthetics.shape_functions import hertwig_division, anti_hertwig_division, \
    mask_division_through_centroid, split_spiral
from masked_unet.transforms.transform_functions import apply_affine_matrix, crop_nd_roi, label_defragmentation
from masked_unet.transforms.transform_modules import Rescale3D, MyPadding, Random3DRotation, Random3DScaling
from masked_unet.utils.dataframe_utils import join_datasets
from masked_unet.utils.io_utils import load_tif, save_yaml, save_tif, save_text
from masked_unet.utils.utils import expand_regex
from masked_unet.utils.io_utils import makedirs
from scipy.spatial.transform import Rotation as R

"""
This module contains operations done on dataset level
like creating/listing mother shapes
dividing shapes
augmenting them
...

Operations take a list of files, some parameters as input and RETURN their outputs as dataframe 
(saving of the df is done outside of the function if needed)"""


######################################################
#
#                   Initialize datasets
#
######################################################


def list_paths(input_files, output_dir):
    df_out = pd.DataFrame()
    # fill with paths
    df_out["path"] = input_files
    df_out["name"] = [split(p)[1] for p in input_files]
    df_out.to_csv(join(output_dir, "list.csv"), index=False)
    return df_out


######################################################
#
#                   Transform dataset
#
######################################################

class Transformation(torch.nn.Module):
    def __init__(self, **parameters):
        super().__init__()
        self.parameters = parameters

    @abstractmethod
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        pass

    def __str__(self):
        return "{}".format(self.__class__.__name__)

    def get_parameters(self):
        return self.parameters


class Rotate(Transformation):
    def __init__(self, rotation, mode="nearest", reshape=True):
        self.mode = mode
        self.reshape = reshape
        self.op_mat = R.as_matrix(rotation)
        euler_rot = rotation.as_euler("xyz", degrees=True)
        super().__init__(RotMode=mode, RotReshape=reshape, RotX=euler_rot[0], RotY=euler_rot[1], RotZ=euler_rot[2])

    def __call__(self, tensor):
        out = apply_affine_matrix(tensor=tensor, op_mat=self.op_mat, mode=self.mode, reshape=self.reshape)
        return out


class Rescale(Transformation):
    def __init__(self, scale, mode):
        self.rescale_fn = Rescale3D(scale=scale, reshape=True, mode=mode)
        super().__init__(RescaleFactor=scale, RescaleMode=mode)

    def __call__(self, tensor):
        out = self.rescale_fn(tensor)
        return out


class Padding(Transformation):
    def __init__(self, pad, pad_label, padding_mode):
        super().__init__(PadMode=padding_mode, PadLabel=pad_label, Padding=pad)
        self.padding_fn = MyPadding(pad=pad, mode=padding_mode, pad_label=pad_label)

    def __call__(self, tensor):
        out = self.padding_fn(tensor)
        return out

    def get_parameters(self):
        out = self.parameters
        out["Padding"] = str(out["Padding"])
        return out


class Cropping(Transformation):
    def __init__(self, bg_label):
        self.bg_label = bg_label
        super().__init__(CroppedBG=bg_label)

    def __call__(self, tensor):
        out = crop_nd_roi(tensor, bg_label=self.bg_label)
        return out


class Defragment(Transformation):
    def __init__(self, label1, label2):
        self.label1 = label1
        self.label2 = label2
        super().__init__(DefragLabel1=label1, DefragLabel2=label2)

    def __call__(self, tensor):
        out = label_defragmentation(tensor, label_1=self.label1, label_2=self.label2)
        return out


######################################################
#
#                   Augment dataset
#
######################################################

class RandomRotate(Transformation):
    def __init__(self, mode="nearest", reshape=True):
        self.rdm_rot_fn = Random3DRotation(mode=mode, reshape=reshape)
        super().__init__(RdmRotMode=mode, RdmRotReshape=reshape)

    def __call__(self, tensor):
        out = self.rdm_rot_fn(tensor)
        return out

    def get_parameters(self):
        rot_euler = R.from_matrix(self.rdm_rot_fn.get_affine_mat()).as_euler("xyz", degrees=True)
        info = {"RotX": rot_euler[0], "RotY": rot_euler[1], "RotZ": rot_euler[2]}
        return info


class RandomRescale(Transformation):
    def __init__(self, min_scale, max_scale, mode="nearest"):
        self.rdm_scale_fn = Random3DScaling(min_scale=min_scale, max_scale=max_scale, mode=mode, reshape=True)
        super().__init__()

    def __call__(self, tensor):
        out = self.rdm_scale_fn(tensor)
        return out

    def get_parameters(self):
        info = {"ScaleFactor": self.rdm_scale_fn.scale}
        return info


class RandomCentroidDiv(Transformation):
    def __init__(self, mother_label):
        self.mother_label = mother_label
        self.rdm_dir = None
        super().__init__(Division="RandomCentroidDiv", MotherLabel=mother_label)

    def __call__(self, tensor):
        self.rdm_dir = 2 * torch.rand(tensor.ndim) - 0.5 + 1e-8
        mother_mask = torch.eq(tensor, self.mother_label)
        sister_mask = mask_division_through_centroid(mother_mask=mother_mask,
                                                     normal_vec=self.rdm_dir, discrete=True)
        return tensor + sister_mask.int()

    def get_parameters(self):
        info = super().get_parameters()
        info.update({f"DivNormalVec{i}": float(v) for i, v in enumerate(self.rdm_dir)})
        return info


######################################################
#
#                   DIVISIONS
#
######################################################


class Hertwig(Transformation):
    def __init__(self, mother_label):
        self.mother_label = mother_label
        super().__init__(Division="Hertwig", MotherLabel=mother_label)

    def __call__(self, tensor):
        mother_mask = torch.eq(tensor, self.mother_label)
        sister_mask = hertwig_division(mother_mask, discrete=True)
        output = tensor.int() + sister_mask
        return output


class AntiHertwig(Transformation):
    def __init__(self, mother_label):
        self.mother_label = mother_label
        super().__init__(Division="AntiHertwig", MotherLabel=mother_label)

    def __call__(self, tensor):
        mother_mask = torch.eq(tensor, self.mother_label)
        sister_mask = anti_hertwig_division(mother_mask, discrete=True)
        output = tensor.int() + sister_mask
        return output


class OrientedDiv(Transformation):
    def __init__(self, mother_label, orientation):
        self.orientation = orientation
        self.mother_label = mother_label
        str_orientation = {f"NormPlane{i + 1}": x for i, x in enumerate(orientation)}
        super().__init__(Division="OrientedDiv", MotherLabel=mother_label, **str_orientation)

    def __call__(self, tensor):
        mother_mask = torch.eq(tensor, self.mother_label)
        sister_mask = mask_division_through_centroid(mother_mask, normal_vec=self.orientation)
        output = tensor + sister_mask.int()
        return output


class SplitSpiral(Transformation):
    def __init__(self, mother_label, vr=0.5):
        super().__init__(Division="SplitSpiral", MotherLabel=mother_label)
        self.mother_label = mother_label
        self.vr = vr

    def __call__(self, tensor):
        mother_mask = torch.eq(tensor, self.mother_label)
        sister_mask = split_spiral(mother_mask, check=False, vr=self.vr)
        output = tensor + sister_mask.int()
        return label_defragmentation(output, label_1=1, label_2=2)


######################################################
#
#                   From command-line
#
######################################################

def perform_transform(input_files, output_dir, operation, no_suffix):
    makedirs(output_dir)
    df_out = pd.DataFrame()
    for curr_idx, path_in in enumerate(input_files):
        try:
            # 1. handle loading
            img_in = torch.from_numpy(load_tif(path_in))
            # perform operation
            img_out = operation(img_in)
            # handle savings
            name_in = split(splitext(path_in)[0])[1]
            if no_suffix:
                name_out = name_in + ".tif"
            else:
                name_out = "{}_{}.tif".format(name_in, operation)
            path_out = join(output_dir, name_out)
            save_tif(img_out, path_out)
            # save in df
            info = operation.get_parameters()
            df_out.loc[curr_idx, ["input_path", "path", "name", *info.keys()]] = [abspath(path_in), abspath(path_out),
                                                                                  name_out, *info.values()]
        except FileNotFoundError:
            print("FAILED ", path_in)
            save_text(path_in, join(output_dir, "skipped.txt"))
    df_out.to_csv(join(output_dir, str(operation)) + ".csv", index=False)
    return df_out


def perform_augment(input_files, output_dir, operation, n_augment):
    makedirs(output_dir)
    df_out = pd.DataFrame()
    for path_in in enumerate(input_files):
        # 1. handle loading
        img_in = torch.from_numpy(load_tif(path_in))
        # handle savings
        name_in = split(splitext(path_in)[0])[1]
        for n in range(n_augment):
            # perform operation
            img_out = operation(img_in)
            name_out = "{}_{}_{:04d}.tif".format(name_in, operation, n)
            path_out = join(output_dir, name_out)
            save_tif(img_out, path_out)
            # save in df
            info = operation.get_parameters()
            curr_idx = len(df_out.index)
            df_out.loc[curr_idx, ["input_path", "path", "name", *info.keys()]] = [abspath(path_in), abspath(path_out),
                                                                                  name_out, *info.values()]
    df_out.to_csv(join(output_dir, str(operation)) + ".csv", index=False)
    return df_out


def operation_from_config(config_dict):
    config_copy = config_dict.copy()
    op_cls = config_dict.pop("command")
    output_dir = makedirs(config_dict.pop("output_dir"))
    input_files = expand_regex(config_dict.pop("input_files"), discard_unfound=True)
    if op_cls == "list":
        out = list_paths(input_files=input_files, output_dir=output_dir)
    elif op_cls == "JoinDatasets":
        mothers = [pd.read_csv(f) for f in input_files]
        daughters = [pd.read_csv(f) for f in config_dict.pop("daughters", [])]
        out = join_datasets(mothers=mothers, daughters=daughters)
        out.to_csv(join(output_dir, "join_datasets.csv"), index=False)
    elif op_cls in TRANSFORMATIONS.keys():
        no_suffix = config_dict.pop("no_suffix")
        op = TRANSFORMATIONS[op_cls](**config_dict)
        out = perform_transform(input_files=input_files, output_dir=output_dir, operation=op,
                                no_suffix=no_suffix)
    elif op_cls in AUGMENTATIONS.keys():
        n_augment = config_dict.pop("n_augment")
        op = AUGMENTATIONS[op_cls](**config_dict)
        out = perform_augment(input_files=input_files, output_dir=output_dir, operation=op, n_augment=n_augment)
    else:
        print("EXPECTED A COMMAND")
        out = None
    save_yaml(config_copy, join(output_dir, "params.yaml"))
    return out


TRANSFORMATIONS = {"rotate": Rotate, "rescale": Rescale, "padding": Padding, "cropping": Cropping,
                   "Hertwig": Hertwig, "AntiHertwig": AntiHertwig,
                   "OrientedDiv": OrientedDiv, "RdmCentroidDiv": RandomCentroidDiv, "SplitSpiral": SplitSpiral,
                   "Defrag": Defragment}
AUGMENTATIONS = {"random_rotate": RandomRotate, "random_rescale": RandomRescale}


def operation_from_args(args):
    parser = argparse.ArgumentParser(prog="dataset_operations",
                                     description='Script used to apply an operation on a list of files', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("output_dir", type=str, help="Where to save the output files")
    parser.add_argument("input_files", type=str, nargs="+", help="Files on which to operate")
    subparser = parser.add_subparsers(dest="command")
    # LIST
    list_parser = subparser.add_parser("list", help="list files")
    # ROTATE
    rotate_parser = subparser.add_parser("rotate", help="rotate files")
    rotate_parser.add_argument("rotation", type=float, nargs=3, help="rotation in euler coordinates")
    rotate_parser.add_argument("mode", type=str, choices=["nearest", "bilinear", "bicubic"],
                               default="nearest", help="Interpolation mode")
    rotate_parser.add_argument("reshape", type=bool, default=True,
                               help="If output image should be reshaped to fit the original")
    rotate_parser.add_argument("--no-suffix", default=False, action="store_true",
                               help="If true does not append a suffix to the output file")
    # RESCALE
    rescale_parser = subparser.add_parser("rescale", help="rescale files")
    rescale_parser.add_argument("scale", type=float, help="scaling in float, 1 is no scaling")
    rescale_parser.add_argument("mode", type=str, choices=["nearest", "bilinear", "bicubic"],
                                default="nearest", help="Interpolation mode")
    rescale_parser.add_argument("--no-suffix", default=False, action="store_true",
                                help="If true does not append a suffix to the output file")
    # PADDING
    pad_parser = subparser.add_parser("padding", help="pad border of images")
    pad_parser.add_argument("pad", type=lambda x: tuple(map(int, x.split(','))),
                            help="how much to pad the image: ex 1,2,1,1")
    pad_parser.add_argument("pad_label", type=int, default=1, help="label to use to pad the image")
    pad_parser.add_argument("padding_mode", type=str,
                            help="How to pad image, 'constant', 'reflect', 'replicate' or 'circular'")
    pad_parser.add_argument("--no-suffix", default=False, action="store_true",
                            help="If true does not append a suffix to the output file")
    # CROPPING
    crop_parser = subparser.add_parser("cropping", help="crop border of images")
    crop_parser.add_argument("bg_label", type=int, default=0, help="background label")
    crop_parser.add_argument("--no-suffix", default=False, action="store_true",
                             help="If true does not append a suffix to the output file")
    # RANDOM ROTATE
    rdm_rotate_parser = subparser.add_parser("random_rotate", help="Randomly rotate files")
    rdm_rotate_parser.add_argument("n_augment", type=int, help="number of random rotation per image")
    rdm_rotate_parser.add_argument("mode", type=str, choices=["nearest", "bilinear", "bicubic"],
                                   default="nearest", help="Interpolation mode")
    rotate_parser.add_argument("reshape", type=bool, default=True,
                               help="If output image should be reshaped to fit the original")
    # RANDOM RESCALE
    rdm_rescale_parser = subparser.add_parser("random_rescale", help="Randomly rescale files")
    rdm_rescale_parser.add_argument("n_augment", type=int, help="number of rescales to do per image")
    rdm_rescale_parser.add_argument("scale_range", type=int, nargs=2, help="min and max scale to use")
    rdm_rescale_parser.add_argument("mode", type=str, choices=["nearest", "bilinear", "bicubic"],
                                    default="nearest", help="Interpolation mode")

    # DEFRAGMENTATION
    defrag_parser = subparser.add_parser("Defrag", help="Defragment a division in two connex regions")
    defrag_parser.add_argument("--label1", type=int, default=1, help="label of first connex component")
    defrag_parser.add_argument("--label2", type=int, default=2, help="label of second connex component")
    defrag_parser.add_argument("--no-suffix", default=False, action="store_true",
                               help="If true does not append a suffix to the output file")

    # HERTWIG DIVISION
    hertwig_parser = subparser.add_parser("Hertwig", help="Divide along principal axis through centroid")
    hertwig_parser.add_argument("--mother_label", type=int, default=1, help="label to divide")
    hertwig_parser.add_argument("--no-suffix", default=False, action="store_true",
                                help="If true does not append a suffix to the output file")
    # ANTI-HERTWIG DIVISION
    anti_hertwig_parser = subparser.add_parser("AntiHertwig")
    anti_hertwig_parser.add_argument("--mother_label", type=int, default=1, help="label to divide")
    anti_hertwig_parser.add_argument("--no-suffix", default=False, action="store_true",
                                     help="If true does not append a suffix to the output file")

    # CENTROID MARKING
    centroid_parser = subparser.add_parser("Centroid", help="Divide along minimal axis through centroid")
    centroid_parser.add_argument("--mother_label", type=int, default=1, help="label to divide")
    centroid_parser.add_argument("radius_center", type=int, default=1, help="Radius of the centroid")
    centroid_parser.add_argument("--no-suffix", default=False, action="store_true",
                                 help="If true does not append a suffix to the output file")

    # RANDOM DIVISION THROUGH CENTER
    rdm_div_centroid_parser = subparser.add_parser("RdmCentroidDiv", help="Randomly divide through centroid")
    rdm_div_centroid_parser.add_argument("--mother_label", type=int, default=1, help="label to divide")
    rdm_div_centroid_parser.add_argument("--vr", type=float, default=0.5, help="volume-ratio")
    rdm_div_centroid_parser.add_argument("--no-suffix", default=False, action="store_true",
                                         help="If true does not append a suffix to the output file")

    # CUSTOM DIVISION FOR SPIRAL SHAPES
    split_spiral_parser = subparser.add_parser("SplitSpiral", help="Custom division for spiral shapes")
    split_spiral_parser.add_argument("--mother_label", type=int, default=1, help="label to divide")
    split_spiral_parser.add_argument("--no-suffix", default=False, action="store_true",
                                     help="If true does not append a suffix to the output file")

    # ORIENTED TISSUE DIVISION
    oriented_div_parser = subparser.add_parser("OrientedDiv", help="Divide through centroid along given direction")
    oriented_div_parser.add_argument("--mother_label", type=int, default=1, help="label to divide")
    oriented_div_parser.add_argument("normal_vec", type=float, nargs='+', default=[0, 0, 0],
                                     help="Normal vector to the division plane")
    oriented_div_parser.add_argument("--no-suffix", default=False, action="store_true",
                                     help="If true does not append a suffix to the output file")

    # JOINING DATASETS
    joining_parser = subparser.add_parser("JoinDatasets", help="Command to merge dataframes together")
    joining_parser.add_argument("--daughters", nargs="*", help="Optional dataframes to use as daughter outputs")

    # call function
    args = parser.parse_args(args)
    print(args)
    operation_from_config(vars(args))


if __name__ == '__main__':
    operation_from_args(sys.argv[1:])
