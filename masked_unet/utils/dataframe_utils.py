import os.path

import pandas as pd
from numpy.random import shuffle


def split_df(df, pct_split, key=None):
    """
    Split a dataset in 2 datasets using a key, all elements having the same key are put in the same dataset
    Args:
        df: dataframe
        pct_split: which percent to split in a and the rest is in b
        key: key along which to split, same key elements stay together
    Returns:
        df_a: dataframe
        df_b: dataframe
    """
    assert 0 < pct_split < 1, "Expected splitting percentage to be in [0, 1]"
    if key is None:
        keys = list(range(len(df)))
        shuffle(keys)
        idx_split = int(pct_split * len(keys))
        df_a = df.iloc[keys[:idx_split]]
        df_b = df.iloc[keys[idx_split:]]
    else:
        keys = df[key].unique()
        shuffle(keys)
        idx_split = int(pct_split * len(keys))
        keys_a = keys[:idx_split]
        df_a = df.loc[df[key].isin(keys_a)]
        df_b = df.loc[~df[key].isin(keys_a)]
    assert len(df_a) + len(df_b) == len(df), "Division failed"
    return df_a, df_b


def grouped_split_df(df, pct_split, key=None, uniform_col=None):
    """
    Split a dataset in 2 datasets while maintaining the ratio of as much as possible
    Args:
        df: dataframe
        pct_split: which percent to split in df_a, the rest is in df_b
        key: key along which to split, same key elements stay together
        uniform_col: Values that should be split uniformly
    Returns:
        df_a: dataframe
        df_b: dataframe
    """
    if uniform_col is None:
        return split_df(df=df, pct_split=pct_split, key=key)
    assert 0 < pct_split < 1, "Expected splitting percentage to be in [0, 1]"
    df_a, df_b = pd.DataFrame(), pd.DataFrame()
    for name, group in df.groupby(uniform_col, dropna=False):
        df_a_tmp, df_b_tmp = split_df(group, pct_split=pct_split, key=key)
        df_a = pd.concat([df_a, df_a_tmp], ignore_index=True)
        df_b = pd.concat([df_b, df_b_tmp], ignore_index=True)
    assert len(df_a) + len(df_b) == len(df), "Failed split"
    return df_a, df_b


def train_test_split_df(df, train_ratio, test_val_ratio, division_key=None, uniform_col=None):
    """
    Split a dataset in 3 splits (no intersection)
    Args:
        df: dataframe to split (along the rows)
        division_key: divisions with the same values should stay together
        train_ratio: ratio of the original df that goes in the train split
        test_val_ratio: ratio of the original df that goes in the test split
        uniform_col: column of values to try and split uniformly
    Returns:
        tuple of dataframes (train, test, val)
    """
    assert 0 <= train_ratio <= 1 and 0 <= test_val_ratio <= 1, "Ratios should be between 0 and 1"
    if uniform_col is None:
        train_df, other = split_df(df=df, pct_split=train_ratio, key=division_key)
        test_df, val_df = split_df(df=other, pct_split=test_val_ratio, key=division_key)
    else:
        train_df, other = grouped_split_df(df, pct_split=train_ratio, key=division_key, uniform_col=uniform_col)
        test_df, val_df = grouped_split_df(other, pct_split=test_val_ratio, key=division_key, uniform_col=uniform_col)
    return train_df, test_df, val_df


def join_datasets(mothers: list[pd.DataFrame], daughters: list[pd.DataFrame] = None) -> pd.DataFrame:
    """

    Args:
        mothers: list of dataframe considered as mother datasets
        daughters: (optional)
    Returns:
        merged dataframes
    """
    df_out = mothers.pop(0)
    try:
        df_out = df_out.drop(columns=["input_path"])
    except KeyError:
        pass
    for df in mothers:
        df_out = df_out.merge(df, how="outer", left_on="path", right_on="input_path", suffixes=("_left", "_right"))
        # remove old name and move old file to input file
        df_out = df_out.drop(columns=["name_left", "input_path"])
        df_out = df_out.rename(columns={"path_right": "path", "name_right": "name", "path_left": "input_path"})
    if daughters is not None:
        try:
            df_out = df_out.drop(columns=["input_path"])
        except KeyError:
            pass
        df_daughter = daughters.pop(0)
        for df in daughters:
            df_daughter = df_daughter.merge(df, how="outer", left_on="path", right_on="input_path",
                                            suffixes=("_left", "_right"))
            df_daughter = df_daughter.drop(columns=["name_left", "input_path"])
            df_daughter = df_daughter.rename(
                columns={"path_right": "path", "name_right": "name", "path_left": "input_path"})
        # merge mothers and daughters
        df_out = df_out.merge(df_daughter, how="inner", left_on="path", right_on="input_path",
                              suffixes=("_left", "_right"))
        df_out.drop(columns=["input_path"])
        df_out = df_out.rename(columns={"path_left": "mother", "name_left": "mother_name",
                                        "path_right": "daughter", "name_right": "daughter_name"})
        df_out["division_key"] = df_out.apply(lambda x: os.path.commonprefix([x["mother_name"], x["daughter_name"]]), axis=1)
    return df_out


def k_fold_split_df(df: pd.DataFrame, k: int, col_fold: str = "Fold") -> pd.DataFrame:
    """
    Given a dataframe split it in separate folds
    Args:
        df: dataframe
        k: number pf folds we want to do
        col_fold: column name on which to indicate the fold index, default "Fold"
    Returns:
        a df with a new column indicating which element is in which fold
    """
    n_ = len(df)
    idx = [i % k for i in range(n_)]
    shuffle(idx)
    df[col_fold] = idx  # set values of the folds
    return df


def stratified_k_fold_split_df(df: pd.DataFrame, k: int, stratify_col: str = None,
                               col_fold: str = "Fold") -> pd.DataFrame:
    """
    Stratified k-Fold is a variation of the standard k-Fold CV technique
    which is designed to be effective in cases of target imbalance.
    Args:
        df: dataframe
        k: number of folds we want to do
        stratify_col: Values that should be present in same proportion in all folds
        col_fold: column name on which to indicate the fold index, default "Fold"
    Returns:
        a df with a new column indicating which element is in which fold
    """
    df_out = df.copy()
    if stratify_col is None:
        df_out = k_fold_split_df(df=df_out, k=k, col_fold=col_fold)
    else:
        df_out = df_out.groupby(stratify_col).apply(k_fold_split_df, k=k, col_fold=col_fold)
    return df_out
