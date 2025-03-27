from functools import wraps
from os.path import abspath, join

# internal
from masked_unet.utils.graph_utils import convert_voxels_to_mesh
from masked_unet.utils.io_utils import makedirs
from masked_unet.utils.io_utils import save_text, save_tif
from masked_unet.utils.voxels_utils import one_hot
from torch.utils.tensorboard import SummaryWriter
from torchsummary import summary


#############################
#   						#
#      Tensorboard part		#
#       					#
#############################

def safe(f):
    """wrap function with try / catch
    Args:
        f ([type]): function to wrap
    """

    @wraps(f)
    def new_func(*args, **kwargs):
        try:
            f(*args, **kwargs)
        except Exception as e:
            print("{} failed with {}".format(f.__name__, e))

    return new_func


class TensorboardLogger:
    def __init__(self, log_dir: str = "./tensorboard_logs"):
        self.log_dir = log_dir
        self.tensorboard_run_path = abspath(join(log_dir, "default"))
        self.tensorboard_writer = SummaryWriter(self.tensorboard_run_path)

    @safe
    def log_graph(self, model, X) -> None:
        if self.tensorboard_writer is not None:
            model.eval()
            self.tensorboard_writer.add_graph(model, X, use_strict_trace=False)

    @safe
    def log_scalar(self, data, name="", step=0) -> None:
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_scalar(name, data, step)

    @safe
    def log_scalars(self, data, name="", step=0) -> None:
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_scalars(main_tag=name, tag_scalar_dict=data, global_step=step)

    @safe
    def log_text(self, data, name="", step=0) -> None:
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_text(tag=name, text_string=data, global_step=step)

    @safe
    def log_weights(self, model, step=0) -> None:
        if self.tensorboard_writer is not None:
            for name, weight in model.named_parameters():
                self.tensorboard_writer.add_histogram(name, weight, step)
                self.tensorboard_writer.add_histogram(f'{name}.grad', weight.grad, step)

    @safe
    def log_figure(self, figure, name="", step=0) -> None:
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_figure(tag=name, figure=figure, global_step=step, close=True)

    @safe
    def log_hparams(self, hparam_dict, metric_dict, run_name=None):
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_hparams(hparam_dict=hparam_dict, metric_dict=metric_dict, run_name=run_name)

    @safe
    def log_volume(self, volume, name="", step=0, with_face=True) -> None:
        if self.tensorboard_writer is not None:
            if volume.ndim == 3:
                volume = one_hot(volume, dim=0)[1:]  # remove background, may remove later?
            vertices, faces, colors = convert_voxels_to_mesh(voxels=volume)
            if with_face:
                self.log_mesh(vertices, faces, colors, name, step)
            else:
                self.log_mesh(vertices, None, colors, name, step)

    @safe
    def log_mesh(self, vertices, faces=None, colors=None, name="", step=0) -> None:
        camera_dict = {}
        light_dict = {}
        if faces is not None:
            # https://threejs.org/docs/#api/en/materials/Material.opacity
            material_dict = {
                "transparent": True,
                "side": 1,
                "opacity": 0.5,
            }
        else:
            material_dict = {}
        config_dict = {"camera": camera_dict, "light": light_dict, "material": material_dict}
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_mesh(vertices=vertices, colors=colors,
                                             faces=faces,
                                             tag=name, global_step=step, config_dict=config_dict)
            self.tensorboard_writer.flush()

    @safe
    def log_model(self, model, input_size, model_name="model"):
        if self.tensorboard_writer is not None:
            out = str(summary(model, input_size, device=model.device))
            save_text(text=out, out_path=join(self.log_dir, model_name))

    @safe
    def close(self):
        self.tensorboard_writer.close()


#############################
#   						#
#    	my functions		#
#   						#
#############################


def log_dict(dictionary, out_path):
    """
    Saves dict in a text file
    """
    txt = "\n".join([f"{k}:{v}" for k, v in dictionary.items()])
    save_text(txt, out_path)


def log_arguments(arguments, out_path):
    """
    Saves arguments in a text file
    """
    txt = "{}\n".format(arguments)
    save_text(txt, out_path)


def save_batch(batch, output_dir):
    """
    Save a batch prediction and return the path dict
    Args:
        batch: Dictionary containing "prediction", "data", "targets", and "info"
        output_dir: Directory where to save the batch
    Returns:
        Dict containing paths where batch predictions and other are saved
    """
    out_dir = makedirs(output_dir)
    keys = batch["info"]["division_key"]
    data_pth = [join(out_dir, f"{key}_input.tif") for key in keys]
    preds_pth = [join(out_dir, f"{key}_pred.tif") for key in keys]
    targets_pth = [join(out_dir, f"{key}_target.tif") for key in keys]
    for i, key in enumerate(keys):
        save_tif(batch["data"][i], data_pth[i])
        save_tif(batch["prediction"][i], preds_pth[i])
        save_tif(batch["targets"][i], targets_pth[i])
    return {"data": data_pth, "pred": preds_pth, "targets": targets_pth}
