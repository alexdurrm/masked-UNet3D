from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from pandas import read_csv

# internal
from masked_unet.utils.dataframe_utils import train_test_split_df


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
    parser = ArgumentParser("Code to randomly split a dataframe in train.csv/test.csv/val.csv", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("dataframe", type=str, help="path to the original dataframe to split in train")
    parser.add_argument("--division_key", type=str, default=None, help="Key used to split, default is index. Ensures that the same values from this column stay in the same set.")
    parser.add_argument("--train_ratio", type=float, default=0.8,
                        help="Ratio of the initial dataframe used in the train set")
    parser.add_argument("--test_val_ratio", type=float, default=0.5, help="Ratio of the remaining dataframe used in test set, the remainding is used in val set.")
    parser.add_argument("--uniform_col", type=str, default=None, help="Key to dispatch uniformly in all sets. Ensure that same values from this column are almost equally present in all sets.")
    args = parser.parse_args()
    main(args)
