from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from os.path import abspath, join

from pandas import DataFrame

# internal
from masked_unet.synthetics.shape_modules import SYNTHETIC_SHAPES
from masked_unet.utils.io_utils import makedirs
from masked_unet.utils.iter_utils import get_iterator_from_args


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
    parser = ArgumentParser("create_synthetic_shapes", description="Script to create synthetic shapes", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("output_dir", type=str, help="Directory where to save the synthetic shape")
    parser.add_argument("shape", type=str, choices=list(SYNTHETIC_SHAPES.keys()),
                        help="The synthetic shape category to create.\n"
                             "'Cuboid': 'parametric' instanciation takes (a,b,c) setting principal axes. 'geometric' take (a,b,c) setting elongation, flatness, and volume.\n"
                             "'Ellipsoid: 'parametric' instanciation takes (a,b,c) setting principal axes. 'geometric' take (a,b,c) setting elongation, flatness, and volume.\n"
                             "'Rod': 'parametric' takes (a,b) setting length and radius. 'geometric' takes (a,b) setting elongation and volume.\n"
                             "'Spiral': 'parametric' takes (a,b,c) setting base length, height, and radius.")
    parser.add_argument("param_type", choices=["parametric", "geometric", "shape"],
                        type=str, help="How to interpret the given parameters, \n"
                                       "'parametric' gives the base parameters of the shapes: its axes length.\n"
                                       "'geometric' computes the shape parameters from the given elongation, flatness, and volume.\n"
                                       "'shape' computes the shape parameters from the expected output image size x,y,z.")
    parser.add_argument("iteration_mode", type=str, default="grid", choices=["grid", "random", "randint"],
                        help="Iteration mode used to select parameters. \n"
                             "'grid': Instanciate shapes with all sets of integer parameters in the specified space.\n"
                             "'random': Instanciate N shapes with randomly selected sets of parameters from the specified space.\n"
                             "'randint': Instanciate N shapes with randomly selected sets of integer parameters from the specified space.")
    parser.add_argument("param_space", nargs="+", type=str,
                               help="Parameters used to instantiate shapes, give the name of the parameter (a,b,c) then the range from which it is selected depending on the iteration_mode.\n"
                                    "If iteration_mode is 'grid' should be of the form 'a:[min,]max[,step]] b:[min,]max[,step]]"
                                    " [c:[min,]max[,step]]]'\n"
                                    "If iteration_mode is 'random' or 'randint' should be of the form 'N a:low,high "
                                    "b:low,high [c:low,high]' where N is the number of required samples.")
    args = parser.parse_args()
    print(args)
    main(output_dir=args.output_dir, shape=args.shape, param_type=args.param_type,
         iteration_mode=args.iteration_mode, param_space=args.param_space)