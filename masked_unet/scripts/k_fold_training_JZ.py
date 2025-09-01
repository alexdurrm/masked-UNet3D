import argparse
import os
from copy import deepcopy
from os.path import join

import pandas as pd
import ray
from ray.tune import CLIReporter
from ray.tune.search import BasicVariantGenerator

# internal
from masked_unet.controller.control_functions import get_optimizer, get_scheduler
from masked_unet.controller.trainer import RayTrainer
from masked_unet.dataset.unetdataset import get_data
from masked_unet.losses.losses import get_loss
from masked_unet.losses.metric_functions import volume_ratio, get_accuracy
from masked_unet.losses.metric_modules import get_metrics
from masked_unet.model.Unet3D import get_model
from masked_unet.utils.dataframe_utils import stratified_k_fold_split_df, grouped_split_df
from masked_unet.utils.io_utils import load_yaml, save_text, load_dataframe, load_tif
from masked_unet.utils.io_utils import makedirs
from masked_unet.utils.voxels_utils import post_process


def analysis_fn(df_row):
    pred = load_tif(df_row["pred_label"], True)
    target = load_tif(df_row["targets"], True)
    df_row["pred_accuracy"] = get_accuracy(pred, target, labels=(1, 2), dims=(-1, -2, -3)).item()
    df_row["pred_volume_ratio"] = volume_ratio(pred, label1=1, label2=2, dim=(-1, -2, -3)).item()
    return df_row


def get_fold_train_test_val(main_dataset, fold, division_key, stratify_col):
    """ Given a base dataset and a fold number, retrieve train, val and test sets"""
    # creates a fold specific dataset indicating which item belong to train/test/val
    fold_df_pth = join(ray.tune.get_context().get_trial_dir(), f"df_fold{fold}.csv")
    if not os.path.exists(fold_df_pth):
        print(f"SPLIT DATASETS FOR FOLD {fold}")
        # load and split main dataset
        base_dataset = load_dataframe(main_dataset)
        # retrieve test set by fold id
        test_df = base_dataset[base_dataset["Fold"] == fold]
        train_val_df = base_dataset[base_dataset["Fold"] != fold]
        # Split into train/val
        val_df, train_df = grouped_split_df(df=train_val_df, pct_split=0.1, key=division_key, uniform_col=stratify_col)
        train_df = train_df.assign(Split="Train")
        val_df = val_df.assign(Split="Val")
        test_df = test_df.assign(Split="Test")
        # save
        dataset = pd.concat([train_df, val_df, test_df], ignore_index=True)
        dataset.to_csv(fold_df_pth, index=False)
    else:
        print(f"LOAD DATASETS FOR FOLD {fold}")
        # load dataset already existent
        dataset = pd.read_csv(fold_df_pth)
        train_df = dataset[dataset["Split"] == "Train"]
        val_df = dataset[dataset["Split"] == "Val"]
        test_df = dataset[dataset["Split"] == "Test"]
    return train_df, test_df, val_df


def train_fold(config, base_config):
    trial_dir = ray.tune.get_context().get_trial_dir()
    fold = config["Fold"]
    print(f"STARTING train_fold : {fold} in {trial_dir}\n{config}")
    # handle datasets
    config = deepcopy(base_config)
    main_dataset = config["main_dataset"]
    division_key = config.get("division_key", None)
    stratify_col = config.get("stratify_col", None)
    train_df, test_df, val_df = get_fold_train_test_val(main_dataset, fold, division_key, stratify_col)
    # Get training elements
    model = get_model(config.get("model"))
    optimizer = get_optimizer(config.get("optimizer"), model=model)
    loss_fn = get_loss(config.get("loss"))
    metrics_dict = get_metrics(config.get("metrics", None))
    scheduler = get_scheduler(config.get("scheduler", None), optimizer)
    train_conf = config.get("train_dataset")
    dl_train = get_data(train_conf, dataframe=train_df)
    dl_val = get_data(config.get("val_dataset", train_conf), dataframe=val_df)

    ckpt_every = config["training"].get("ckpt_every", 1)
    val_every = config["training"].get("val_every", 1)
    n_iter = config["training"].get("epochs", None)
    iter_type = "epoch"
    if n_iter is None:
        n_iter = config["training"].get("steps")
        iter_type = "step"

    trainer = RayTrainer(model=model, optimizer=optimizer,
                         loss_fn=loss_fn, lr_scheduler=scheduler,
                         metrics_fn=metrics_dict, post_process_fn=post_process, devices=None, trial_dir=trial_dir)
    # checkpoints
    if checkpoint := ray.tune.get_checkpoint():
        with checkpoint.as_directory() as tmp_checkpoint_dir:
            print(f"LOADING PREVIOUS CHECKPOINT: {tmp_checkpoint_dir}")
            trainer.load_checkpoint(os.path.join(tmp_checkpoint_dir, 'checkpoint.ckpt'))

    trainer.train(dl_train=dl_train, n_iter=n_iter, dl_val=dl_val, iter_type=iter_type, ckpt_every=ckpt_every, val_every=val_every)

    # EVALUATION
    print(f"EVALUATING NETWORK ON MAIN DATASET")
    # 4. TEST DATASET OF TRAIN + VAL + TEST
    dl_test = get_data(config.get("test_dataset", None), dataframe=test_df)
    output_dir = os.path.join(trial_dir, "Predictions", "Dataset")
    test_results = trainer.evaluate_dataset(dl_test, output_dir, analysis_fn)
    test_results = test_results[["pred_accuracy", "pred_volume_ratio"]].mean().to_dict()
    print(f"ENDED EVALUATION ON MAIN DATASET")

    # EVALUATE ON OTHER DATASETS
    i = 0
    while True:
        i += 1
        test_ds_name = f"test_dataset{i}"
        print(f"EVALUATING {test_ds_name}")
        try:
            dl_test = get_data(config[test_ds_name])
        except KeyError:
            print("CANCELLING EVALUATION")
            break
        output_dir = os.path.join(trial_dir, "Predictions", test_ds_name)
        # evaluate
        result = trainer.evaluate_dataset(dl_test, output_dir, analysis_fn)
        print(f"ENDED TEST {test_ds_name} WITH DF LEN: {len(result)}")
    return test_results


def main(base_config, dataset_pth, k, stratify_col=None, division_key=None, name=None, address=None, cpus_per_trial=10,
         gpus_per_trial=4,
         total_time_s=None):
    """
    Launches a k-fold training on the given dataset with the specified config
    """
    # 1. Join the ray cluster
    storage = os.path.abspath(os.curdir)
    if address is None:
        ray.init()
    else:
        ray.init(address=address, storage=storage)
    print("Nodes in the Ray cluster: {} / Ray cluster config: {}".format(ray.nodes(), ray.cluster_resources()))

    # 2. Get needed config for k-fold using ray tune
    search_space = {"Fold": ray.tune.grid_search(list(range(k)))}  # search over k folds
    search_algo = BasicVariantGenerator(constant_grid_search=True)  # Required constant grid for k-folds

    # 3. get components for ray tuning
    reporter = CLIReporter(metric_columns=["loss", "accuracy"])
    tune_config = ray.tune.TuneConfig(num_samples=1, time_budget_s=total_time_s, search_alg=search_algo)
    run_config = ray.tune.RunConfig(name=name, storage_path=storage, progress_reporter=reporter)

    # 4. Start or resume the cross-validation
    log_path = os.path.join(storage, name)
    fold_dataset_ckpt = os.path.join(log_path, "main_fold_dataset.csv")
    base_config["main_dataset"] = fold_dataset_ckpt
    base_config["stratify_col"] = stratify_col
    base_config["division_key"] = division_key
    if os.path.exists(fold_dataset_ckpt):
        print("RESUME K-FOLD")
        search_algo.restore_from_dir(dirpath=log_path)
        # resume training
        trainable = ray.tune.with_resources(
            trainable=ray.tune.with_parameters(train_fold, base_config=base_config.copy()),
            resources={"cpu": cpus_per_trial, "gpu": gpus_per_trial})
        tuner = ray.tune.Tuner.restore(path=log_path, trainable=trainable, resume_unfinished=True,
                                       resume_errored=False, restart_errored=False)
    else:
        print("START NEW K-FOLD")
        dataset = pd.read_csv(dataset_pth)
        makedirs(log_path)
        dataset = stratified_k_fold_split_df(df=dataset, k=k, stratify_col=stratify_col, col_fold="Fold")
        dataset.to_csv(fold_dataset_ckpt, index=False)
        # launch training
        trainable = ray.tune.with_resources(
            trainable=ray.tune.with_parameters(train_fold, base_config=base_config.copy()),
            resources={"cpu": cpus_per_trial, "gpu": gpus_per_trial})
        tuner = ray.tune.Tuner(trainable=trainable, tune_config=tune_config,
                               param_space=search_space, run_config=run_config)
    result_grid = tuner.fit()
    result_grid.get_dataframe().to_csv(f"results_{name}.csv", index=False)

    # 5. get the mean accuracy of all the models
    out = "Number of results:{}\n".format(len(result_grid))
    for i, result in enumerate(result_grid):
        if result.error:
            out += "Trial #{} had an error:{}\n".format(i, result.error)
        else:
            out += "Trial #{} finished successfully with a mean accuracy metric of:{}\n".format(
                i, result.metrics["pred_accuracy"])
    print(out)
    save_text(out_path=f"results_{name}.txt", text=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="k_fold_training", description="Performs a k_fold cross validation training: launches k trainings with different test subsets.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # main params
    parser.add_argument("base_config", type=str, help="Base configuration file to use, a .yaml file containing architecture parameters and so on.")
    parser.add_argument("dataset", type=str, help="Base dataset on which to perform the k-fold cross ")
    parser.add_argument("--k", type=int, default=10, help="Number of folds to perform, default=10")
    parser.add_argument("--stratify", type=str, nargs='+', help="Columns of the dataset to use as stratification, ensure that similar values in that column is equally shared in each fold.")
    parser.add_argument("--division_key", type=str, help="Column of the dataset to keep in the same splits, ensure that similar values are in the same set (train/test/val).")
    # resource parameters
    parser.add_argument("--name", type=str, help="Name of the directory where to save the set of trainings folds")
    parser.add_argument("--address", type=str, help="Address of the main ray server, useful if launched from multiple nodes.")
    parser.add_argument("--cpus_per_trial", type=int, default=10, help="number of CPUs used per worker (1 worker handle 1 fold training), default=10")
    parser.add_argument("--gpus_per_trial", type=int, default=2, help="number of GPUs used per worker, default=2")
    parser.add_argument("--total_time_s", type=int, help="total expected time in seconds, ends the k-fold after that")
    parser.add_argument("--available_gpus", type=int, nargs="+", default=None, help="Defines the gpus id that are accessible by the script")
    # load arguments
    args = parser.parse_args()
    main_config = load_yaml(args.base_config)
    print("BASE CONFIG: ", main_config)
    if args.available_gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str,args.available_gpus))  # Only GPUs 0 and 1 are visible.
    # launch cross-validation
    main(base_config=main_config, dataset_pth=args.dataset, k=args.k, stratify_col=args.stratify,
         division_key=args.division_key,
         name=args.name, address=args.address, cpus_per_trial=args.cpus_per_trial, gpus_per_trial=args.gpus_per_trial,
         total_time_s=args.total_time_s)
