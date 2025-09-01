import os
import tempfile
from os.path import join, dirname

import torch
from ray import tune
from torch import GradScaler
from torch.nn import DataParallel

# internal
from masked_unet.controller.control_functions import get_devices, test_dataloader, process_img
from masked_unet.utils.io_utils import makedirs
from masked_unet.utils.io_utils import save_model, load_model, load_checkpoint, save_tif
from masked_unet.utils.logging_utils import TensorboardLogger


#################################################################################
#                                                                               #
#                                   TRAINER				  						#
#                       Class used to train a model 							#
#                                                                               #
#################################################################################

class BaseTrainer:
    """ Perform a training and simply logs the training state in the terminal """

    def __init__(self, model, optimizer, loss_fn, lr_scheduler=None,
                 metrics_fn=None, post_process_fn=None, devices: str | list[str | torch.device] | None = None):
        self.model = load_model(model)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.post_process_fn = post_process_fn
        # optional elements
        self.lr_scheduler = lr_scheduler
        self.metrics_dict = {} if metrics_fn is None else metrics_fn

        # logging params
        self.val_every = 1
        self.ckpt_every = 1
        self.ckpt_dir = makedirs("Checkpoints")

        # working states
        self._iter_stop = None
        self._iter_type = None
        self.dataloader_train, self.dataloader_val = None, None
        self.iter_train, self.iter_val = None, None
        self._current_iter = 0
        self._current_step = 0
        self._current_epoch = 0
        self.n_oom = 0

        # device parameters
        self.devices = None
        self.scaler = None
        self.push_to_devices(devices)  # set devices and scaler here

    def push_to_devices(self, devices: str | list[str] | None = None) -> list[torch.device]:
        """
        Push the necessary objects to the given devices
        """
        self.devices = get_devices(devices)
        # 1. use DataLoader if multiple GPUs, else use the simple module
        if len(self.devices) > 1 and not isinstance(self.model, DataParallel):
            self.model = DataParallel(self.model, device_ids=self.devices, output_device=self.devices[0])
        # 2. Pushes what can be to main device
        self.model.to(self.devices[0])
        self.scaler = GradScaler(self.devices[0].type)
        return self.devices

    def can_continue(self):
        return self._current_iter <= self._iter_stop

    def _should_checkpoint(self):
        return (self.ckpt_every > 0) and (self._current_iter % self.ckpt_every) == 0

    def _should_validate(self):
        return (self.dataloader_val is not None) and self.val_every > 0 and (self._current_iter % self.val_every) == 0

    def _log_metrics(self, losses, metrics, mode):
        str_metrics = "[{} {}] Epoch: {} / Step: {} / Loss: {:3f} ".format(mode.upper(),
                                                                           self._iter_type.upper(),
                                                                           self._current_epoch,
                                                                           self._current_step,
                                                                           losses.mean().item())
        str_metrics += " ".join([f"/ {k}: {v.mean().item()}" for k, v in metrics.items()])
        print(str_metrics)

    def save_checkpoint(self, path: str):
        """
        Save a checkpoint of the Trainer main objects
        Args:
            path: where to save the checkpoint
        Returns:
            a dict ready to be saved
        """
        checkpoint = {
            "current_step": self._current_step,
            "current_epoch": self._current_epoch,
            "model_state": self.model.module.state_dict() if isinstance(self.model,
                                                                        DataParallel) else self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.lr_scheduler.state_dict() if self.lr_scheduler else None,
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str, load_optimizer: bool = True, load_scheduler: bool = True):
        """
        Loads a checkpoint to resume a training
        Args:
            path: where is the checkpoint saved
            load_optimizer: If it should load the optimizer state
            load_scheduler: If it should load the scheduler state
        """
        checkpoint = load_checkpoint(path)
        self._current_step = checkpoint["current_step"]
        self._current_epoch = checkpoint["current_epoch"]
        self.model.load_state_dict(checkpoint["model_state"])
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if load_scheduler and self.lr_scheduler:
            self.lr_scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.push_to_devices(self.devices)

    def resume_training(self, ckpt_path: str, load_optimizer: bool = True, load_scheduler: bool = True, **kwargs):
        self.load_checkpoint(ckpt_path, load_optimizer=load_optimizer, load_scheduler=load_scheduler)
        self.train(**kwargs)

    def _handle_OOM(self):
        print('HAD AN OOM ERROR')
        self.n_oom += 1
        torch.cuda.empty_cache()

    def fit(self, X: torch.Tensor, y: torch.Tensor, item_weights: torch.Tensor = None):
        """
        Given input X and output y, fit the model's parameters to fit the data
        Args:
            X: input tensor [B,C,...]
            y: target tensor [B,(C,)...]
            item_weights: (optional) weight tensor [B,(C,),...] optional weight assigned to each item.
            By default, broadcast from batch, then channel, etc.
        """
        # 0. puts the model in training mode
        self.model.train()
        self.optimizer.zero_grad()
        # 1. make prediction and get loss
        with torch.autocast(self.devices[0].type):
            y_hat = self.predict(X)
            item_losses = self.evaluate_prediction(y_hat, y, weights=item_weights)
        mean_loss = item_losses.mean()
        # 2. do retro-propagation
        if self.scaler is None:
            mean_loss.mean().backward()
            self.optimizer.step()
        else:
            self.scaler.scale(mean_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        # 3. return prediction and loss
        return y_hat, item_losses

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """
        Given an input tensor, perform a model inference
        Args:
            X: input torch.Tensor [B,C,...]
        Returns:
            y_hat: torch.Tensor [B,C,...] predicted output f(X)
        """
        # 1. make prediction
        return self.model(X.to(self.devices[0]))

    def evaluate_prediction(self, y_hat: torch.Tensor, y: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        """
        Computes the loss function given the predicted value y_hat and target y.
        Optionally ponder the loss with weights
        Args:
            y_hat: predicted torch.Tensor [B,C,...]
            y: target torch.Tensor [B,C,...]
            weights: (optional) torch.Tensor [B,(C,(...,)] weights to ponder the loss with, broadcasts from the left
        Returns:
            loss: torch.Tensor [B,] containing the loss value of each item in the batch
        """
        # 1. compute loss
        loss = self.loss_fn(y_hat, y)
        if weights:
            # 2. ponder loss by weights
            assert weights.ndim <= loss.ndim, f"Incompatible weights and loss shapes, {weights.shape}, {loss.shape}"
            loss = loss * weights.to(device=loss.device).view(*weights.shape, *(1,) * (loss.ndim - weights.ndim))
        # 3. return mean loss per item
        return loss.reshape(y.shape[0], -1).mean(dim=-1)

    def get_prediction_metrics(self, y_hat: torch.Tensor, y: torch.Tensor) -> dict:
        metrics = {}
        for name, metric_fn in self.metrics_dict.items():
            metrics[name] = metric_fn(y_hat, y).detach().cpu()
        return metrics

    #########################
    #       TRAINING        #
    #########################

    def train(self, dl_train, n_iter: int, dl_val=None, iter_type: str = "epoch", ckpt_every: int = 1,
              val_every: int = 1):
        """
        Launch all the steps of a complete Training
        Args:
            dl_train: training dataloader to set model parameters
            n_iter: number of training iterations to perform
            dl_val: validation dataloader to perform validation
            iter_type: kind of iteration to perform, either "epoch" or "step"
            ckpt_every: number of iterations between each checkpoint
        """
        # save input and target samples
        sample_batch = next(iter(dl_train))
        save_tif(sample_batch["data"][0], out_path="sample_data.tif")
        save_tif(sample_batch["targets"][0], out_path="sample_target.tif")
        # setup variables
        self.dataloader_train = dl_train
        self.dataloader_val = dl_val
        self._iter_type = iter_type
        self._iter_stop = self._current_iter + n_iter
        self.ckpt_every = ckpt_every
        self.val_every = val_every
        # set variables depending on iter type
        if self._iter_type == "step":
            self._current_iter = self._current_step
            training_epoch_or_step = self._step_iteration
            self.iter_train = iter(self.dataloader_train)
            if self.dataloader_val is not None:
                self.iter_val = iter(self.dataloader_val)
        elif self._iter_type == "epoch":
            self._current_iter = self._current_epoch
            training_epoch_or_step = self._epoch_iteration
        else:
            raise ValueError(f"Unrecognized iteration type {self._iter_type}")
        # training loop
        try:
            while self.can_continue():
                try:
                    self._current_iter += 1
                    iter_out = training_epoch_or_step()
                    self._post_iteration(iter_out)
                except torch.cuda.OutOfMemoryError:
                    self._handle_OOM()
        except KeyboardInterrupt:
            print("Ending Training after interruption!")
        # post training
        finally:
            self._post_train()

    def _epoch_iteration(self):
        """ Main loop when iteration mode is 'epoch' """
        # 1. train part
        preds, losses, metrics = self.train_epoch(self.dataloader_train)
        self._log_metrics(losses=losses, metrics=metrics, mode="train")
        # 2. validation part
        if self._should_validate():
            val_preds, val_losses, val_metrics = self.validation_epoch(self.dataloader_val)
            self._log_metrics(losses=val_losses, metrics=val_metrics, mode="val")
            iter_out = {"training": (preds, losses, metrics), "validation": (val_preds, val_losses, val_metrics)}
        else:
            iter_out = {"training": (preds, losses, metrics), "validation": None}
        return iter_out

    def _step_iteration(self):
        """ Main loop when iteration mode is 'step' """
        # 1. train part
        try:
            batch_train = next(self.iter_train)
        except StopIteration:
            self.iter_train = iter(self.dataloader_train)
            batch_train = next(self.iter_train)
            self._current_epoch += 1
        preds, losses, metrics = self.train_step(batch_train)
        self._log_metrics(losses=losses, metrics=metrics, mode="train")
        # 2. validation part
        if self._should_validate():
            try:
                batch_val = next(self.iter_val)
            except StopIteration:
                self.iter_val = iter(self.dataloader_val)
                batch_val = next(self.iter_val)
            val_preds, val_losses, val_metrics = self.validation_step(batch_val)
            self._log_metrics(losses=val_losses, metrics=val_metrics, mode="val")
            iter_out = {"training": (preds, losses, metrics), "validation": (val_preds, val_losses, val_metrics)}
        else:
            iter_out = {"training": (preds, losses, metrics), "validation": None}
        return iter_out

    def _post_iteration(self, iter_out):
        # checkpoint
        if self._should_checkpoint():
            self.save_checkpoint(
                join(self.ckpt_dir, f"checkpoint_E{self._current_epoch}_S{self._current_step}.pt"))
        # Increment learning_rate scheduler
        if self.lr_scheduler:
            self.lr_scheduler.step()

    def _post_train(self):
        """
        Perform operations and last logging at the end of the Training
        """
        self.save_checkpoint(join(self.ckpt_dir, f"last_checkpoint_E{self._current_epoch}_S{self._current_step}.pt"))
        path_model = save_model(model=self.model, out_path="model.pt")
        print("NUMBER OF OOM: {} \nModel saved at: {}".format(self.n_oom, path_model))

    def train_epoch(self, dataloader):
        """
        Handle a whole epoch on the training data
        """
        # update epoch
        self._current_epoch += 1
        losses = torch.Tensor()
        metrics = {name: torch.Tensor() for name in self.metrics_dict.keys()}
        preds = None
        for batch in dataloader:
            try:
                preds, step_loss, step_metrics = self.train_step(batch)
                losses = torch.cat([losses, step_loss], dim=0)
                for name, val in step_metrics.items():
                    metrics[name] = torch.cat([metrics[name], val], dim=0)
            except torch.cuda.OutOfMemoryError:
                self._handle_OOM()
        return preds, losses, metrics

    def train_step(self, batch):
        """
        Execute a Training step with backprop
        return: final predictions, losses, and metrics
        """
        self._current_step += 1
        # increment step
        X = batch["data"].to(self.devices[0])
        y = batch["targets"].to(self.devices[0])
        info = batch["info"]
        # 1. Update network weights to fit the data
        y_hat, losses = self.fit(X=X, y=y, item_weights=info.get("item_weights", None))
        # 2. Post-Process
        if self.post_process_fn is not None:
            y_hat = self.post_process_fn(y_hat, y)
        # 3. Extract and log metrics
        metrics = self.get_prediction_metrics(y_hat, y)
        return y_hat.cpu(), losses.detach().cpu(), metrics

    #########################
    #       VALIDATION      #
    #########################

    def validation_epoch(self, dataloader):
        """
        Perform validation_epoch on the whole dataloader_val
        """
        losses = torch.Tensor()
        metrics = {name: torch.Tensor() for name in self.metrics_dict.keys()}
        preds = None
        with torch.no_grad():
            for batch_val in dataloader:
                try:
                    preds, step_loss, step_metrics = self.validation_step(batch_val)
                    losses = torch.cat([losses, step_loss], dim=0)
                    for name, val in step_metrics.items():
                        metrics[name] = torch.cat([metrics[name], val], dim=0)
                except torch.cuda.OutOfMemoryError:
                    self._handle_OOM()
        return preds, losses, metrics

    def validation_step(self, batch):
        """ Perform a single validation step """
        self.model.eval()
        metrics = {}
        with torch.no_grad():
            X = batch["data"]
            y = batch["targets"].to(self.devices[0])
            info = batch["info"]
            with torch.autocast(self.devices[0].type):
                y_hat = self.predict(X)
                losses = self.evaluate_prediction(y_hat, y, weights=info.get("item_weights", None))
            # Post-process
            if self.post_process_fn is not None:
                y_hat = self.post_process_fn(y_hat, y)
            # metrics extraction
            metrics = self.get_prediction_metrics(y_hat, y)
        return y_hat.cpu(), losses.detach().cpu(), metrics


##################################################################################
#
#                                   OTHER TRAINERS
#
##################################################################################

class Trainer(BaseTrainer):
    """ Trainer with common tensorboard logging options """

    def __init__(self, model, optimizer, loss_fn, *args, **kwargs):
        super().__init__(model, optimizer, loss_fn, *args, **kwargs)
        self.sample_every = 1
        self.sample_dir = makedirs("TrainingPreds")
        self.logger = TensorboardLogger()

    def train(self, dl_train, n_iter: int, dl_val=None, iter_type: str = "epoch", ckpt_every=1, val_every=1,
              sample_every=1):
        self.sample_every = sample_every
        return super().train(dl_train=dl_train, n_iter=n_iter, dl_val=dl_val, iter_type=iter_type,
                             ckpt_every=ckpt_every, val_every=val_every)

    def should_sample(self):
        return (self.sample_every > 0) and (self._current_iter % self.sample_every) == 0

    def _log_metrics(self, losses, metrics, mode):
        """Unified logging function"""
        super()._log_metrics(losses, metrics, mode)
        step_loss = losses.mean().detach().item()
        self.logger.log_scalar(step_loss, name=f"{mode.lower()}_loss", step=self._current_step)
        for name, val in metrics.items():
            self.logger.log_scalar(val.mean().item(), name=f"{mode.lower()}_{name}", step=self._current_step)

    def save_checkpoint(self, *args, **kwargs):
        super().save_checkpoint(*args, **kwargs)
        # perform weight logs
        self.logger.log_weights(self.model.module if isinstance(self.model, DataParallel) else self.model,
                                step=self._current_iter)

    def _post_iteration(self, iter_out):
        super()._post_iteration(iter_out)
        _, losses, *_ = iter_out["training"]
        if iter_out["validation"]:
            _, val_losses, *_ = iter_out["validation"]
            self.logger.log_scalars(data={"train": losses.mean().item(), "validation": val_losses.mean().item()},
                                    name="TrainValLosses", step=self._current_step)
        if self.should_sample():
            self._save_sample()

    def _save_sample(self):
        """ Save a model inference on both train and val sets """
        with torch.no_grad():
            with torch.autocast(self.devices[0].type):
                # 1. training set
                # predict
                batch = self.dataloader_train.dataset.__getitem__(0)
                batch = self.dataloader_train.dataset.collate_fn([batch])
                X, y, info = batch["data"], batch["targets"], batch["info"]
                pred = self.predict(X.to(self.devices[0])).detach().cpu()
                if self.post_process_fn is not None:
                    pred = self.post_process_fn(pred, y)
                # # save prediction
                key = info.get("division_key", ["sample"])[0]
                name = f"train_{key}_E{self._current_epoch}_S{self._current_step}"
                save_tif(pred[0], join(self.sample_dir, f"{name}.tif"))
                self.logger.log_volume(pred[0], step=self._current_step, name=name)
                # 2. validation set
                if self.dataloader_val is not None:
                    # predict
                    batch = self.dataloader_val.dataset.__getitem__(0)
                    batch = self.dataloader_val.dataset.collate_fn([batch])
                    X, y, info = batch["data"], batch["targets"], batch["info"]
                    pred = self.predict(X.to(self.devices[0])).detach().cpu()
                    if self.post_process_fn is not None:
                        pred = self.post_process_fn(pred, y)
                    # # save prediction
                    key = info.get("division_key", ["sample"])[0]
                    name = f"val_{key}_E{self._current_epoch}_S{self._current_step}"
                    save_tif(pred[0], join(self.sample_dir, f"{name}.tif"))
                    self.logger.log_volume(pred[0], step=self._current_step, name=name)


class RayTrainer(BaseTrainer):
    """ Trainer used with Ray tune """
    def __init__(self, model, optimizer, loss_fn, lr_scheduler=None,
                 metrics_fn=None, post_process_fn=None, devices: str | list[str | torch.device] | None = None,
                 trial_dir: str = ""):
        super().__init__(model, optimizer, loss_fn, lr_scheduler, metrics_fn,
                         post_process_fn, devices)
        self.trial_dir = trial_dir
        self.ckpt_dir = join(self.trial_dir, self.ckpt_dir)

    def _post_iteration(self, iter_out):
        # Increment learning_rate scheduler
        if self.lr_scheduler:
            self.lr_scheduler.step()

        with tempfile.TemporaryDirectory(dir=os.curdir) as tmp_checkpoint_dir:
            # In standard DDP training, where the model is the same across all ranks,
            # only the global rank 0 worker needs to save and report the checkpoint
            _, losses, metrics = iter_out["training"]
            checkpoint_metrics = {
                "loss": losses.mean().item(),
                **{name: val.mean().item() for name, val in metrics.items()},
            }
            if iter_out.get("validation", False):
                _, val_losses, val_metrics = iter_out.get("validation")
                checkpoint_metrics.update({
                    "val_loss": val_losses.mean().item(),
                    **{"val_" + name: val.mean().item() for name, val in val_metrics.items()},
                })
            checkpoint = None
            if self._should_checkpoint():
                self.save_checkpoint(join(tmp_checkpoint_dir, "checkpoint.ckpt"))
                checkpoint = tune.Checkpoint.from_directory(tmp_checkpoint_dir)
            tune.report(checkpoint_metrics, checkpoint=checkpoint)

    def _post_train(self):
        """
        Perform last logging at the end of the Training
        """
        with tempfile.TemporaryDirectory(dir=os.curdir) as tmp_checkpoint_dir:
            self.save_checkpoint(join(tmp_checkpoint_dir, f"last_checkpoint.pt"))
        path_model = save_model(model=self.model, out_path=join(self.trial_dir, "model.pt"))
        print("NUMBER OF OOM: {} \nModel saved at: {}".format(self.n_oom, path_model))

    def evaluate_dataset(self, dl_test, output_dir, analysis_fn):
        """ Maked predictions on given dataset and return the results """
        # 0. make predictions
        df, df_pth = test_dataloader(self.model, dataloader=dl_test, output_dir=output_dir, device=self.devices[0])
        # 1. convert yhat raw prediction to labeled prediction
        df = process_img(df, process_fn=self.post_process_fn, output_dir=dirname(df_pth), col_output="pred_label",
                         col_kwargs={"y_hat": "pred", "y": "targets"})
        # 3. analyze the predictions
        test_results = df.apply(analysis_fn, axis=1)
        test_results.to_csv(join(output_dir, "test.csv"), index=False)
        return test_results


TRAINERS = {"basetrainer": BaseTrainer, "trainer": Trainer, "raytrainer": RayTrainer}
