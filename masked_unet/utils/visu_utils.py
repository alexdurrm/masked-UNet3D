import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import colormaps, rcParams
from matplotlib.colors import rgb2hex

# internal
from masked_unet.utils.io_utils import load_tif
from masked_unet.utils.type_utils import to_numpy_convert

#################################################################################
#           																	#
#           					GRAPH_UTILS			  							#
#   Store functions used to make charts and graphs								#
#   arrays used here should be numpy array and of shape [w,d,h]					#
#   																			#
#################################################################################

# color used to plot labelled volumes
DEFAULT_CMAP = "viridis"
FONT_SIZE = 15

rc = {'font.size': FONT_SIZE,
      'font.family': 'Arial',
      'axes.labelsize': FONT_SIZE,
      'legend.fontsize': FONT_SIZE,
      'legend.title_fontsize': FONT_SIZE + 3,
      'axes.titlesize': FONT_SIZE + 3,
      'xtick.labelsize': FONT_SIZE - 2,
      'ytick.labelsize': FONT_SIZE - 2}
rcParams.update(rc)
sns.set_theme(font="Arial", style="whitegrid", rc=rc)


#############################
#                           #
#       utility functions	#
#       					#
#############################

def get_cmap(name_cmap, sampling):
    """
    Get a colormap
    Args:
        name_cmap: name of the expected colormap
        sampling: number of elements in this colormap
    Returns:
        colormap
    """
    return colormaps[name_cmap].resampled(sampling)


def get_color_dict(unique_vals, cmap=DEFAULT_CMAP, as_integer=False):
    """
    Retrieve a dict of {label: color}
    Args:
        unique_vals: list of integer labels
        cmap: colormap (str)
        as_integer: (bool) if True return colors [0,255] else [0,1]
    Returns:
        A dict with their corresponding hexadecimal color
    """
    colors = get_cmap(cmap, len(unique_vals))(np.arange(max(unique_vals) + 1), bytes=as_integer)
    return {k: v for k, v in zip(unique_vals, colors)}


def get_rdm_color_dict(unique_vals):
    """
    Retrieve a random dict of {label: color}
    Args:
        unique_vals: list of integer labels
    Returns:
        A dict with their corresponding hexadecimal color
    """
    state = np.random.RandomState(0)  # force random to be actually non-random
    color_arr = list(state.uniform(0, 1, (len(unique_vals), 3)))
    color_arr = [rgb2hex(color) for color in color_arr]
    color_dict = {i: color_arr[i] for i in range(len(unique_vals))}
    return color_dict


#################
#   			#
#   3D plots	#
#   			#
#################
@to_numpy_convert(0)
def single_3d_plot(label_vol, channels=None, ax=None, visu=False, **kwargs):
    """
    Plot a single 3D object
    volume: 3d numpy array [w, d, h] containing integer labels
    channels: list of which labels to display
    ax: optional axes object used if there is already a figure to draw on
    kwargs: key word arguments concerning the plot
    return: Figure if a new figure is created, else axes
    """
    assert isinstance(label_vol, np.ndarray), "Expected numpy ndarray"
    assert np.issubdtype(label_vol.dtype, np.integer), "Expected label array"
    assert label_vol.ndim == 3, "Expected a 3D array"
    # make a new figure if needed
    is_new_plot = ax is None
    if is_new_plot:
        fig = plt.figure(figsize=kwargs.pop("figsize", (10, 12)))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
    # extract a color per label
    channels = np.unique(label_vol) if channels is None else channels
    color_dict = get_color_dict(channels, cmap=kwargs.pop("cmap", DEFAULT_CMAP))
    vox_plot = np.isin(label_vol, channels)
    colors = np.vectorize(color_dict.get, excluded=[1], otypes=[np.ndarray])(label_vol, np.array([0] * 4))
    ax.voxels(vox_plot, facecolors=colors, alpha=0.5)
    ax.set(**kwargs)
    # if is the main plotting function
    if is_new_plot:
        # show if needed
        if visu:
            plt.show()
        else:
            plt.close()
        return fig
    else:
        return ax


def multi_3d_plot(list_volumes, visu=False, list_kwargs=None, **kwargs):
    """
    Plot multiple 3D object
    list_volumes: a list containing 3d numpy array of integer labels
    list_kwargs: list of dictionary used as kwargs for each single_3d_plot
    kwargs: key word arguments concerning the whole figure
    return: Figure
    """
    # get parameters and make figure
    n_vols = len(list_volumes)
    nrows = kwargs.pop("nrows", int(n_vols ** 0.5 + 0.5))
    ncols = kwargs.pop("ncols", int(n_vols / nrows + 0.5))
    suptitle = kwargs.pop("suptitle", "")
    # start the figure
    fig = plt.figure(figsize=kwargs.get("figsize", (5 * ncols, 5 * nrows)))
    # plot each 3D plot
    for i in range(n_vols):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        ax_kwargs = list_kwargs[i] if list_kwargs else {}
        single_3d_plot(list_volumes[i], ax=ax, **ax_kwargs)
    plt.suptitle(suptitle)
    # show if needed
    if visu:
        plt.show()
    else:
        plt.close()
    # return figure
    return fig


def scatter_3d_plot(df, x, y, z, color, **kwargs):
    """
    Plot a 3D scatter plot from dataframe
    Args:
        df: dataframe
        x: values in x-axis
        y: values in y-axis
        z: values in z-axis
        color: (None) or values used for coloring the plot
        **kwargs: optional kw arguments for scatter3D
    Returns:
        optionally return fig
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_zlabel(z)
    c = None if color is None else df[color]
    p = ax.scatter3D(df[x], df[y], df[z], c=c, **kwargs)
    if color is not None:
        fig.colorbar(p, orientation="vertical", ax=ax, label=color)
    plt.tight_layout()
    plt.show()


#################
#       		#
#   line plots	#
#   			#
#################

def violin_box(data, ax=None, x=None, y=None, hue=None, order=None, hue_order=None, inner="swarm", units="division_key",
               kw_violin=None, kw_box=None, kw_swarm=None, **kwargs):
    # plot violins
    kw_violin = {} if kw_violin is None else kw_violin
    kw_box = {} if kw_box is None else kw_box
    kw_swarm = {} if kw_swarm is None else kw_swarm
    ax = plt.gca() if ax is None else ax
    if inner == "swarm":
        ax = sns.swarmplot(data=data, hue=hue, x=x, y=y, ax=ax, hue_order=hue_order, order=order,
                           size=3, alpha=0.5, dodge=True, marker="x", linewidth=0.5, zorder=1,
                           **kwargs, **kw_swarm)
    if inner == "strip":
        ax = sns.stripplot(data=data, hue=hue, x=x, y=y, ax=ax, hue_order=hue_order, order=order,
                           dodge=True, linewidth=0.5, size=3, alpha=0.4, marker="x", jitter=0.2, zorder=1,
                           **kwargs, **kw_swarm)
    ax = sns.violinplot(data=data, hue=hue, x=x, y=y, ax=ax, hue_order=hue_order, order=order,
                        fill=False, cut=0, gap=0.1, common_norm=False,
                        inner="quarts", scale='width', density_norm="width", bw_adjust=.5,
                        **kwargs, **kw_violin)
    if inner == "line":
        ax = sns.lineplot(data=data, hue=hue, x=x, y=y, ax=ax, hue_order=hue_order, units=units,
                          estimator=None, zorder=0, color="gray", alpha=0.5, size=0.1, marker="X")
    ax = sns.boxplot(data=data, hue=hue, x=x, y=y, ax=ax, hue_order=hue_order, order=order,
                     dodge=True, fill=False, notch=False, showcaps=True,
                     whis=1, gap=0.8, fliersize=0, medianprops={"color": "orange", "linewidth": 2},
                     **kwargs, **kw_box)
    return ax


def plot_dirs_training_logs(directories, labels=None, ax=None, max_plots=100, plot_val=True):
    ax = plt.gca() if ax is None else ax
    labels = directories if labels is None else labels
    assert len(labels) == len(directories), "Expected as many labels as directories"
    for name, dir in zip(labels, directories):
        logs = pd.read_csv(f"{dir}/tensorboard_logs/TBLogs.csv")
        # plot training
        X = logs["loss_step"].dropna()
        y = logs["loss_value"].dropna()
        step = int(len(y) / max_plots)
        if step > 1:
            y = np.convolve(y, np.ones(step) / step, mode='valid')
            s = (len(X) - len(y)) // 2
            r = (len(X) - len(y)) % 2
            ax = plt.plot(X[s:-s - r:step], y[::step], "-", label=name)
        else:
            ax = plt.plot(X, y, label=name)
        # plot val
        if plot_val:
            try:
                vX = logs["val_loss_step"].dropna()
                vy = logs["val_loss_value"].dropna()
                vstep = int(len(vy) / max_plots)
                if vstep > 1:
                    vy = np.convolve(vy, np.ones(vstep) / vstep, mode='valid')
                    vs = (len(vX) - len(vy)) // 2
                    vr = (len(vX) - len(vy)) % 2
                    print(len(vX), len(vy), vs, vr)
                    ax = plt.plot(vX[vs:-vs - vr:vstep], vy[::vstep], "--", color=ax[0].get_color(),
                                  label=f"Val {name}")
                else:
                    ax = plt.plot(vX, vy, "--", color=ax[0].get_color(), label=f"Val {name}")
            except KeyError:
                pass
    return ax


def single_line_plot(X, y=None, ax=None, visu=False, **kwargs):
    """
    Plot a single lineplot
    X, y: arrays to plot, of shapes (N,*) and (N,*)
    ax: optionnal axes object used if there is already a figure to draw on
    kwargs: key word arguments concerning the plot
    return: Figure if a new figure is created, else axes
    """
    # code to make a figure if needed
    if y is None:
        y = X
        X = list(range(len(y)))
    is_new_plot = ax is None
    if is_new_plot:
        fig = plt.figure(figsize=kwargs.get("figsize", (10, 12)))
        ax = fig.gca()
    # actually do the plot
    ax.plot(X, y)
    ax.set(**kwargs)
    # if is the main plotting function
    if is_new_plot:
        # show if needed
        if visu:
            plt.show()
        else:
            plt.close()
        return fig
    else:
        return ax


def multi_line_plot(list_X, list_y, visu=False, list_kwargs=None, **kwargs):
    """
    Plot multiple line plot
    list_X, list_y: list of arrays
    list_kwargs: list of dictionary used as parameter for each line plot
    kwargs: key word arguments concerning the whole figure
    return: Figure
    """
    # get parameters and make figure
    n_plots = len(list_y)
    ncols = kwargs.pop("ncols", int(n_plots ** 0.5 + 0.5))
    nrows = kwargs.pop("nrows", n_plots // ncols)
    suptitle = kwargs.pop("suptitle", "")
    # start the figure
    fig = plt.figure(figsize=kwargs.get("figsize", (4 * ncols, 4 * nrows)))
    # plot each 3D plot
    for i in range(n_plots):
        ax = fig.add_subplot(nrows, ncols, i + 1)
        ax_kwargs = list_kwargs[i] if list_kwargs is not None else {}
        single_line_plot(list_X[i % len(list_X)], list_y[i], ax=ax, **ax_kwargs)
    plt.suptitle(suptitle)
    # show if needed
    if visu:
        plt.show()
    else:
        plt.close()
    # return figure
    return fig


def load_and_visu_volume(path_vol, channels=None, **kwargs):
    """
    Given a path to a volume, load it and display it
    Args:
        path_vol: (str) path to the tif file
        channels: Which channel to display, by default all but 0
    """
    vol = load_tif(path_vol)
    return single_3d_plot(vol, channels, **kwargs)


def load_and_visu_volumes(list_path_vol, channels=None, **kwargs):
    """
    Given a path to a volume, load it and display it
    Args:
        list_path_vol: list of str path to the tif file
        channels: Which channel to display, by default all but 0
    """
    volumes = [load_tif(p) for p in list_path_vol]
    return multi_3d_plot(volumes, channels, **kwargs)
