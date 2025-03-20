from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

# internal
from masked_unet.utils.dataframe_utils import train_test_split_df
from pandas import read_csv


def main(args):
    df = read_csv(args.dataframe)
    try:
        train_df, test_df, val_df = train_test_split_df(df, division_key=args.division_key,
                                                        train_ratio=args.train_ratio,
                                                        test_val_ratio=args.test_val_ratio,
                                                        uniform_col=args.uniform_col)
        assert len(train_df) + len(test_df) + len(val_df) == len(df), "Failed splitting"
        train_df.to_csv("train.csv", index=False)
        test_df.to_csv("test.csv", index=False)
        val_df.to_csv("val.csv", index=False)
    except KeyError:
        print("KEY ERROR: try a key in {}".format(df.columns.values))


if __name__ == '__main__':
    parser = ArgumentParser("Code to randomly split a dataframe in train/test/val", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("dataframe", type=str, help="path to the original dataframe to split")
    parser.add_argument("--division_key", type=str, default=None, help="Key used to split, default is index")
    parser.add_argument("--train_ratio", type=float, default=0.8,
                        help="Ratio of the initial dataframe used in train set")
    parser.add_argument("--test_val_ratio", type=float, default=0.5, help="Ratio of the non training set test set")
    parser.add_argument("--uniform_col", type=str, default=None, help="Key to dispatch uniformly in all splits")
    args = parser.parse_args()
    main(args)
