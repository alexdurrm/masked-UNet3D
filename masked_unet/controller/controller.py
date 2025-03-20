import argparse
from os.path import join
from ray import tune

# internal
from masked_unet.controller.control_functions import get_fine_tuning_config, get_tuning_scheduler, get_optimizer, \
    get_scheduler
from masked_unet.controller.trainer import TRAINERS
from masked_unet.dataset.unetdataset import get_data
from masked_unet.losses.losses import get_loss
from masked_unet.losses.metric_modules import get_metrics
from masked_unet.model.Unet3D import get_model
from masked_unet.utils.io_utils import save_text, save_yaml, load_yaml
from masked_unet.utils.utils import get_date_time
from masked_unet.utils.io_utils import makedirs


#################################################################################
#                                                                               #
#                               Controller			  							#
#   Class used to instantiate a training or evaluation on a network		        #
#   takes care of the configuration parameters and metrics dataframe 			#
#                                                                               #
#################################################################################


class Controller:
    def __init__(self, output_dir, config):
        """
        Instantiate a Controller
        Args:

        """
        # set up the configuration
        self.config = load_yaml(config) if isinstance(config, str) else config
        # start network directory structure
        print("Output dir: ", output_dir)
        self.output_dir = makedirs(output_dir)
        # save the git hash
        save_yaml(self.config, join(self.output_dir, "config.yaml"))
        save_text(get_date_time(), "date.txt")

    def save_config(self, out_path):
        """
        Saves the configuration at the given path
        Args:
            out_path: path where to save the .yaml configuration file
        """
        save_yaml(self.config, out_path)

    def train(self):
        """
        Create a Trainer from configuration and perform a training
        """
        train_conf = self.config.get("training", {})
        trainer = get_trainer(self.config)
        trainer.train(**train_conf)

    def test(self):
        """
        Create a Tester from configuration and perform a testing
        """
        pass  # TODO

    def tune(self):
        """
        Create a Tuner from configuration and perform a tuning
        """
        tuning_config = self.config.get("tuning")
        scheduler = get_tuning_scheduler(tuning_config.pop("scheduler"))
        config = get_fine_tuning_config(tuning_config.pop("config"))

        # reporter = CLIReporter(
        #         # parameter_columns=["l1", "l2", "lr", "batch_size"],
        #         metric_columns=["loss", "accuracy"]
        #     )

        #         resources_per_trial={"cpu": 4, "gpu": gpus_per_trial},
        #         config=config,
        #         num_samples=num_samples,
        #         scheduler=scheduler,
        #         progress_reporter=reporter,
        #         checkpoint_at_end=True,
        #         local_dir=local_dir
        result = tune.run(self.train, config=config, scheduler=scheduler, **tuning_config)

        best_trial = result.get_best_trial("loss", "min", "last")
        best_checkpoint = best_trial.checkpoint.to_air_checkpoint()
        print(f"Best trial config: {best_trial.config}")
        print(f"Best trial final validation loss: {best_trial.last_result['loss']}")
        print(f"Best trial final validation accuracy: {best_trial.last_result['accuracy']}")

        #     print("Best trial final validation_epoch loss: {}".format(
        #         best_trial.last_result["loss"]))
        #     print("Best trial final validation_epoch accuracy: {}".format(
        #         best_trial.last_result["accuracy"]))
        #     with open(join(network_dir, "best_trial.txt")) as f:
        #         f.write(best_trial)


#####################################
#               CLI			 		#
#####################################


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Main program to launch a neural network, \
        takes a config file as configuration but the parameters can be override by command-line arguments')
    subparsers = parser.add_subparsers(dest='cmd')
    parser.add_argument("command", type=str, choices=["train", "test","tune"], help="Action to do")
    parser.add_argument("out_dir", default=".", help="Output directory, default .")
    parser.add_argument("config", type=str, help="Path to the configuration file")
    args = parser.parse_args()

    controller = Controller(output_dir=args.out_dir, config_path=args.config)
    if args.cmd == "train":
        controller.train()
    elif args.cmd == "test":
        controller.test()
    else:
        controller.tune()


def get_trainer(config):
    """
    Retrieve a Trainer object from configuration dict
    Args:
        config: dict containing the loss parameters
    Returns:
        a Trainer object
    """
    if config is None:
        return None
    train_conf = config.pop("trainer")
    cls = train_conf.pop("cls").lower()
    # required
    train_conf["model"] = get_model(config.pop("model"))
    train_conf["optimizer"] = get_optimizer(config.pop("optimizer"), model=train_conf["model"])
    train_conf["dataloader_train"] = get_data(config.pop("train_dataset"))
    train_conf["loss_fn"] = get_loss(config.pop("loss"))
    # optionals
    train_conf["metrics_fn"] = get_metrics(config.pop("metrics", None))
    train_conf["dataloader_val"] = get_data(config.pop("val_dataset", None))
    train_conf["scheduler"] = get_scheduler(config.pop("scheduler", None), train_conf["optimizer"])

    trainer = TRAINERS[cls](**train_conf)
    return trainer
