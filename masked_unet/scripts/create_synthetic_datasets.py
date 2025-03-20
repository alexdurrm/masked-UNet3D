from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from os.path import abspath, join

# internal
from masked_unet.synthetics.shape_modules import SYNTHETIC_SHAPES
from masked_unet.utils.iter_utils import get_iterator_from_args
from masked_unet.utils.io_utils import makedirs
from pandas import DataFrame


def main(output_dir, shape, param_type, iteration_mode, param_space):
    makedirs(output_dir)
    df_out = DataFrame()
    shape_cls = SYNTHETIC_SHAPES[shape]
    param_generator = get_iterator_from_args(param_space, iteration_mode=iteration_mode)
    for i, new_params in enumerate(param_generator):
        shape = shape_cls(**new_params, param_type=param_type)
        info = shape.get_info()
        name_out = "{}_{:06d}.tif".format(shape, i)
        path_out = abspath(join(output_dir, name_out))
        shape.save(path_out)
        df_out.loc[i, ["path", "name", *info.keys()]] = [path_out, name_out, *info.values()]
    df_out.to_csv(join(output_dir, shape_cls.__name__ + ".csv"), index=False)
    return df_out


if __name__ == "__main__":
    parser = ArgumentParser("create_synthetic_shapes", description="Command to create synthetic shapes", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("output_dir", type=str, help="Where to save the synthetic shape")
    parser.add_argument("shape", type=str, choices=list(SYNTHETIC_SHAPES.keys()),
                        help="The synthetic shape category to create")
    parser.add_argument("param_type", choices=["parametric", "geometric", "shape", "common"],
                        type=str, help="How to interpret the given parameters")
    parser.add_argument("iteration_mode", type=str, default="grid", choices=["grid", "random", "randint"],
                        help="Iteration mode used to select parameters. ")
    parser.add_argument("param_space", nargs="+", type=str,
                               help="Parameters used to instantiate shapes, give a range of the shape.\n"
                                    "If iteration_mode is grid should be of the form '[name:]min[,max[,step]]"
                                    " [[name:]min[,max[,step]]]*'\n"
                                    "If iteration_mode is random should be of the form 'N [name:]low,high "
                                    "[[name:]low,high] [[name:]low,high]'")
    args = parser.parse_args()
    print(args)
    main(output_dir=args.output_dir, shape=args.shape, param_type=args.param_type,
         iteration_mode=args.iteration_mode, param_space=args.param_space)