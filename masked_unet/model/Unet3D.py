"""
Code from https://github.com/wolny/pytorch-3dunet
From paper :  DOI:10.48550/ARXIV.1606.06650
"""
import sys

import torch.nn as nn
# internal
from masked_unet.model.buildingBlocks import DoubleConv, create_encoders, create_decoders, number_of_features_per_level
from torch import concat
from torch.nn import Module


class BaseModel(Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device

    def to(self, device):
        self.device = device
        return super().to(device)

    def __str__(self):
        out = super().__str__()
        out += "\nSize: {} bytes".format(sys.getsizeof(self))
        out += '\nNumber of parameters: {}'.format(sum([p.numel() for p in self.parameters()]))
        return out


class Abstract3DUNet(BaseModel):
    """
    Base class for standard and residual UNet.
    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output segmentation masks;
            Note that the of out_channels might correspond to either
            different semantic classes or to different binary segmentation mask.
            It's up to the user of the class to interpret the out_channels and
            use the proper loss criterion during training (i.e. CrossEntropyLoss (multi-class)
            or BCEWithLogitsLoss (two-class) respectively)
        f_maps (int, tuple): number of feature maps at each level of the encoder; if it's an integer the number
            of feature maps is given by the geometric progression: f_maps ^ k, k=1,2,3,4
        final_sigmoid (bool): if True apply element-wise nn.Sigmoid after the
            final 1x1 convolution, otherwise apply nn.Softmax. MUST be True if nn.BCELoss (two-class) is used
            to train the model. MUST be False if nn.CrossEntropyLoss (multi-class) is used to train the model.
        basic_module: basic model for the encoder/decoder (DoubleConv, ExtResNetBlock, ....)
        layer_order (string): determines the order of layers
            in `SingleConv` module. e.g. 'crg' stands for Conv3d+ReLU+GroupNorm3d.
            See `SingleConv` for more info
        num_groups (int): number of groups for the GroupNorm
        num_levels (int): number of levels in the encoder/decoder path (applied only if f_maps is an int)
        is_segmentation (bool): if True (semantic segmentation problem) Sigmoid/Softmax normalization is applied
            after the final convolution; if False (regression problem) the normalization layer is skipped at the end
        conv_kernel_size (int or tuple): size of the convolving kernel in the basic_module
        pool_kernel_size (int or tuple): the size of the window
        conv_padding (int or tuple): add zero-padding added to all three sides of the input
        mask_layer (int): index of the channel used as mask, default none is used
        mask_usage: (str) how it should use the mask layer
    """

    def __init__(self, in_channels, out_channels, final_sigmoid, basic_module, f_maps=64, layer_order='gcr',
                 num_groups=8, num_levels=4, is_segmentation=True, conv_kernel_size=3, pool_kernel_size=2,
                 conv_padding=1, mask_usage="none", conv_padding_mode="zeros",
                 mask_layer=-100, **kwargs):
        super().__init__()
        if isinstance(f_maps, int):
            f_maps = number_of_features_per_level(f_maps, num_levels=num_levels)
        assert isinstance(f_maps, list) or isinstance(f_maps, tuple)
        assert len(f_maps) > 1, "Required at least 2 levels in the U-Net"
        # mask handling
        self.mask_usage = mask_usage
        if mask_layer >= 0:
            assert in_channels > 1 and out_channels > 1, ("Cannot use a mask channel if the total number of channels is"
                                                          "less than 2")
            assert mask_layer < in_channels and mask_layer < out_channels, ("Index of the mask layer should be lower "
                                                                            "than the total number of channels")
            in_channels -= 1
            out_channels -= 1
        self.mask_layer = mask_layer
        # create encoder path
        self.encoders = create_encoders(in_channels, f_maps, basic_module, conv_kernel_size, conv_padding, layer_order,
                                        num_groups, pool_kernel_size, conv_padding_mode, mask_usage)

        # create decoder path
        self.decoders = create_decoders(f_maps, basic_module, conv_kernel_size, conv_padding, layer_order, num_groups,
                                        upsample=True, conv_padding_mode=conv_padding_mode,
                                        mask_usage=mask_usage)

        # in the last layer a 1×1 convolution reduces the number of output
        # channels to the number of labels
        self.final_conv = nn.Conv3d(f_maps[0], out_channels, 1)

        if is_segmentation:
            # semantic segmentation problem
            if final_sigmoid:
                self.final_activation = nn.Sigmoid()
            else:
                self.final_activation = nn.Softmax(dim=1)
        else:
            # regression problem
            self.final_activation = None

    def forward(self, x):
        # 1. extract the mask if given
        if self.mask_layer >= 0:
            mask = x[:, self.mask_layer: self.mask_layer + 1, ...]
            x = concat([x[:, :self.mask_layer, ...], x[:, self.mask_layer + 1:, ...]], dim=1)
        else:
            mask = None
        working_mask = mask if self.mask_usage in ["propagate", "partial"] else None  # use the mask only in some case
        # 2. go through encoding layers
        encoders_features, encoders_masks = [], []
        for encoder in self.encoders:
            encoders_masks.append(working_mask)  # retrieve input mask
            x, working_mask = encoder(x, working_mask)
            # reverse the encoder outputs to be aligned with the decoder
            encoders_features.append(x)
        # 3. go through the decoding layers
        encoders_features = encoders_features[::-1][1:]  # revert the list and remove first element (which is x)
        encoders_masks = encoders_masks[::-1]
        for i, decoder in enumerate(self.decoders):
            # pass the output and mask from the corresponding encoder and the output of the previous decoder
            x, working_mask = decoder(encoder_features=encoders_features[i], x=x, mask=encoders_masks[i])
        # 4. final conv
        x = self.final_conv(x)
        # 5. apply final_activation (i.e. Sigmoid or Softmax) only during prediction, else output logits
        if not self.training and self.final_activation is not None:
            x = self.final_activation(x)
        # 6. concat output and mask
        if mask is not None:
            if self.mask_usage != "none":
                x *= mask
            x = concat([x[:, :self.mask_layer, ...], mask, x[:, self.mask_layer:, ...]], dim=1)
        return x


class UNet3D(Abstract3DUNet):
    """
    3DUnet model from
    `"3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation"
        <https://arxiv.org/pdf/1606.06650.pdf>`.
        Code from https://github.com/wolny/pytorch-3dunet
    Uses `DoubleConv` as a basic_module and nearest neighbor upsampling in the decoder
    """

    def __init__(self, in_channels, out_channels, final_sigmoid=False, f_maps=64, layer_order='gcr',
                 num_groups=8, num_levels=4, is_segmentation=False, conv_padding=1, conv_padding_mode="zeros",
                 mask_layer=-100, mask_usage="none",
                 **kwargs):
        assert mask_usage in ["none", "partial", "propagate", "final"], "Expected mask_usage to be one of those values"
        assert (mask_usage in ["none", "partial"]) or (
                mask_layer >= 0), "When mask_layer<0, only 'none' and 'partial' work"
        super(UNet3D, self).__init__(in_channels=in_channels,
                                     out_channels=out_channels,
                                     final_sigmoid=final_sigmoid,
                                     basic_module=DoubleConv,
                                     f_maps=f_maps,
                                     layer_order=layer_order,
                                     num_groups=num_groups,
                                     num_levels=num_levels,
                                     is_segmentation=is_segmentation,
                                     conv_padding=conv_padding,
                                     conv_padding_mode=conv_padding_mode,
                                     mask_layer=mask_layer,
                                     mask_usage=mask_usage,  # can be ["none","partial","propagate","final"]
                                     **kwargs)


class MaskedUNet3D(UNet3D):
    def __init__(self, in_channels, out_channels, f_maps, num_groups, num_levels, layer_order='gcr', **kwargs):
        super(MaskedUNet3D, self).__init__(in_channels=in_channels,
                                           out_channels=out_channels,
                                           f_maps=f_maps,
                                           layer_order=layer_order,
                                           num_groups=num_groups,
                                           num_levels=num_levels,
                                           final_sigmoid=False,
                                           is_segmentation=False,
                                           conv_padding="same",
                                           conv_padding_mode="zeros",
                                           mask_layer=0,
                                           mask_usage="propagate",
                                           **kwargs)

MODELS = {"unet3d": UNet3D, "maskedUNet3d":MaskedUNet3D}


def get_model(config):
    """
    Retrieve Model from configuration dict
    Args:
        config: dict containing the model parameters
    Returns:
        A model
    """
    if config is None:
        return None
    cls = config.pop("cls").lower()
    model = MODELS[cls](**config)
    return model
