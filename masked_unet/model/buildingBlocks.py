from functools import partial

import torch
from torch import nn as nn
from torch.nn import functional as F


###################################################
#               Masked operations
###################################################

class MaskedConv3d(nn.Conv3d):
    """
    If a mask is given apply it on the output
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x, mask=None):
        x = super().forward(x)
        if mask is not None:
            x = x * mask
        return x, mask


class MaskedReLU(nn.ReLU):
    """ ReLU ignoring values outside the given binary mask. If not mask given takes everything. """

    def __init__(self, *args, **kwargs):
        super(MaskedReLU, self).__init__(*args, **kwargs)

    def forward(self, x, mask=None):
        out = super(MaskedReLU, self).forward(x)
        if mask is not None:
            out = out * mask
        return out, mask


class MaskedMaxPool3d(nn.MaxPool3d):
    """ Max Pooling operation ignoring values outside the given binary mask. If not mask given takes everything. """

    def __init__(self, *args, **kwargs):
        super(MaskedMaxPool3d, self).__init__(*args, **kwargs)

    def forward(self, x, mask=None):
        if mask is not None:
            # forces values outside the mask to be minimal
            outside_mask = (-1 * mask + 1) * torch.min(x)
            masked_input = x * mask  # set outside to 0
            masked_input = masked_input + outside_mask  # set outside to minimal
            out = super(MaskedMaxPool3d, self).forward(masked_input)
            # compute mask
            mask_out = super(MaskedMaxPool3d, self).forward(mask)
            mask_out = mask_out.type(mask.dtype)
            # reset values outside the mask to 0
            out = out * mask_out
        else:
            mask_out = mask
            out = super(MaskedMaxPool3d, self).forward(x)
        return out, mask_out


class MaskedMeanPool3d(nn.AvgPool3d):
    """ Mean Pooling operation ignoring values outside the given binary mask. If not mask given takes everything. """

    def __init__(self, *args, **kwargs):
        super(MaskedMeanPool3d, self).__init__(*args, **kwargs)
        self.mask_kernel = torch.nn.Parameter(
            torch.ones(1, 1, self.kernel_size[0], self.kernel_size[1], self.kernel_size[2]))

    def forward(self, x, mask=None):
        if mask is not None:
            local_x_count = F.conv3d(x * mask, self.mask_kernel, bias=None,
                                     padding=self.padding, dilation=self.dilation, groups=1)
            local_mask_count = F.conv3d(mask, self.mask_kernel, bias=None,
                                        padding=self.padding, dilation=self.dilation, groups=1)
            x = local_x_count / (local_mask_count + 1e-6)
            x = x * (local_mask_count != 0)
        else:
            x = super(MaskedMeanPool3d, self).forward(x)
        return x, mask


class MaskedGroupNorm3d(nn.GroupNorm):
    """
    Group norm ignoring any values outside the given mask
    Following https://arxiv.org/pdf/1803.08494.pdf
    and https://github.com/pytorch/pytorch/issues/81985
    """

    def __init__(self, *args, **kwargs):
        super(MaskedGroupNorm3d, self).__init__(*args, **kwargs)

    def forward(self, x, mask=None):
        if mask is not None:
            # 1. Reshape to group accordingly
            flat_input = torch.reshape(x,
                                       (x.size()[0], self.num_groups, x.size()[1] // self.num_groups, -1))
            flat_mask = torch.reshape(mask, (mask.size()[0], 1, 1, -1))
            # 2. Compute masked mean
            xlen = flat_mask.sum(dim=(-2, -1), keepdim=True)
            mean = (flat_input * flat_mask).sum(dim=(-2, -1), keepdim=True) / xlen
            zero_mean_masked = flat_mask * (flat_input - mean)
            # 3. compute std
            std = ((zero_mean_masked * zero_mean_masked).sum(dim=(-2, -1), keepdim=True) / xlen + 1e-5).sqrt()
            # 4. compute output value
            out = zero_mean_masked / (std + self.eps)
            # 5. reshape for return
            out = torch.reshape(out, x.size())
            # 6. ponder by parameters
            if self.affine:
                out = out * self.weight.reshape(1, self.num_channels, 1, 1, 1) + self.bias.reshape(1, self.num_channels,
                                                                                                   1, 1, 1)
            # mask output
            out = out * mask
        else:
            out = super(MaskedGroupNorm3d, self).forward(x)
        return out, mask


###################################################
#               Partial convolution
###################################################

class MyPartialConv3d(nn.Conv3d):
    """
    Inspired from PartialConv 10.1109/tpami.2022.3209702
    """

    def __init__(self, *args, **kwargs):
        # whether the mask is multichannel or not
        self.multi_channel = kwargs.pop("multi_channel", False)
        padding = kwargs.pop("padding", "same")
        assert padding == "same", f"MyPartialConv3d only accepts padding same, here {padding}"
        padding_mode = kwargs.pop("padding_mode", "zeros")
        assert padding_mode == "zeros", f"MyPartialConv3d only accepts padding_mode zeros, here {padding_mode}"
        super(MyPartialConv3d, self).__init__(*args, **kwargs, padding=padding)
        # define a convolution filter used to compute the convolution mask
        if self.multi_channel:
            self.weight_maskUpdater = torch.ones(self.out_channels, self.in_channels, self.kernel_size[0],
                                                 self.kernel_size[1], self.kernel_size[2])
        else:
            self.weight_maskUpdater = torch.ones(1, 1, self.kernel_size[0], self.kernel_size[1], self.kernel_size[2])

        self.mask_numel = self.weight_maskUpdater.shape[1] * self.weight_maskUpdater.shape[2] * \
                          self.weight_maskUpdater.shape[3] * self.weight_maskUpdater.shape[4]
        self.default_mask = torch.Tensor([])

    def get_default_mask(self, x):
        if self.default_mask.shape != x.shape:
            if self.multi_channel:
                self.default_mask = torch.ones(*x.data.shape, device=x.device)
            else:
                self.default_mask = torch.ones(1, 1, x.data.shape[2], x.data.shape[3], x.data.shape[4], device=x.device)
        return self.default_mask

    def forward(self, x, mask_in=None):
        assert x.ndim == 5, f"Input should be of dim 5 [b,c,d,h,w]. Here dim: {x.ndim}"
        # 1. If the mask is different from previous call: update weights
        mask = self.get_default_mask(x) if mask_in is None else mask_in
        # compute the coefficient of locally masked ratio sum(1)/sum(M)
        with torch.no_grad():
            local_mask_count = F.conv3d(mask, self.weight_maskUpdater.to(mask.device), bias=None,
                                        padding=self.padding, dilation=self.dilation, groups=1)
            mask_ratio = self.mask_numel / (local_mask_count + 1e-5)
            # Condition if there was at least one input value, set update mask to 1, else 0
            mask_ratio = torch.mul(mask_ratio, mask)  # (B,1,D,H,W)
        # 2. Apply normal convolution on data multiplied by the mask
        raw_out = super(MyPartialConv3d, self).forward(torch.mul(x, mask))
        if self.bias is not None:
            # remove bias from normal Conv and add it again after the masked convolution
            bias_view = self.bias.view(1, self.out_channels, 1, 1, 1)
            output = torch.mul(raw_out - bias_view, mask_ratio) + bias_view
            output = torch.mul(output, mask)  # mask again because of biases
        else:
            output = torch.mul(raw_out, mask_ratio)
        # return given mask
        return output, mask_in


###################################################
#               UP-SAMPLING FUNCTIONS
###################################################

class AbstractUpsampling(nn.Module):
    """
    Abstract class for upsampling. A given implementation should upsample a given 5D input tensor using either
    interpolation or learned transposed convolution.
    """

    def __init__(self, upsample):
        super(AbstractUpsampling, self).__init__()
        self.upsample = upsample

    def forward(self, encoder_features, x):
        # get the spatial dimensions of the output given the encoder_features
        output_size = encoder_features.size()[2:]
        # upsample the input and return
        return self.upsample(x, output_size)


class InterpolateUpsampling(AbstractUpsampling):
    """
    Args:
        mode (str): algorithm used for upsampling:
            'nearest' | 'linear' | 'bilinear' | 'trilinear' | 'area'. Default: 'nearest'
            used only if transposed_conv is False
    """

    def __init__(self, mode='nearest'):
        upsample = partial(self._interpolate, mode=mode)
        super().__init__(upsample)

    @staticmethod
    def _interpolate(x, size, mode):
        return F.interpolate(x, size=size, mode=mode)


class TransposeConvUpsampling(AbstractUpsampling):
    """
    Args:
        in_channels (int): number of input channels for transposed conv
            used only if transposed_conv is True
        out_channels (int): number of output channels for transpose conv
            used only if transposed_conv is True
        kernel_size (int or tuple): size of the convolving kernel
            used only if transposed_conv is True
        scale_factor (int or tuple): stride of the convolution
            used only if transposed_conv is True
    """

    def __init__(self, in_channels=None, out_channels=None, kernel_size=3, scale_factor=(2, 2, 2)):
        # make sure that the output size reverses the MaxPool3d from the corresponding encoder
        upsample = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=scale_factor,
                                      padding=1)
        super().__init__(upsample)


class NoUpsampling(AbstractUpsampling):
    def __init__(self):
        super().__init__(self._no_upsampling)


###################################################
#           SingleConv / DoubleConv blocks
###################################################

class SingleConv(nn.Sequential):
    """
    Basic convolutional module consisting of a Conv3d, non-linearity and optional batchnorm/groupnorm. The order
    of operations can be specified via the `order` parameter
    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        kernel_size (int or tuple): size of the convolving kernel
        order (string): determines the order of layers, e.g.
            'cr' -> conv + ReLU
            'crg' -> conv + ReLU + groupnorm
            'cl' -> conv + LeakyReLU
            'ce' -> conv + ELU
        num_groups (int): number of groups for the GroupNorm
        padding (int or tuple):
    """

    def __init__(self, in_channels, out_channels, mask_usage, kernel_size=3, order='gcr', num_groups=8, padding=1,
                 padding_mode="constant"):
        super(SingleConv, self).__init__()
        self.mask_usage = mask_usage
        for name, module in create_conv(in_channels, out_channels, kernel_size, order, num_groups, padding=padding,
                                        padding_mode=padding_mode, mask_usage=mask_usage):
            self.add_module(name, module)

    def forward(self, x, mask=None):
        if self.mask_usage in ["partial", "propagate"]:
            for module in self:
                x, mask = module(x, mask)  # at module scale mask is only accepted for partialOps
        else:
            x = super(SingleConv, self).forward(x)
        return x, mask


class DoubleConv(nn.Sequential):
    """
    A module consisting of two consecutive convolution layers (e.g. BatchNorm3d+ReLU+Conv3d).
    We use (Conv3d+ReLU+GroupNorm3d) by default.
    This can be changed however by providing the 'order' argument, e.g. in order
    to change to Conv3d+BatchNorm3d+ELU use order='cbe'.
    Use padded convolutions to make sure that the output (H_out, W_out) is the same
    as (H_in, W_in), so that you don't have to crop in the decoder path.
    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        encoder (bool): if True we're in the encoder path, otherwise we're in the decoder
        kernel_size (int or tuple): size of the convolving kernel
        order (string): determines the order of layers, e.g.
            'cr' -> conv + ReLU
            'crg' -> conv + ReLU + groupnorm
            'cl' -> conv + LeakyReLU
            'ce' -> conv + ELU
            'pe' -> partialConv + ELU
        num_groups (int): number of groups for the GroupNorm
        padding (int or tuple): add zero-padding added to all three sides of the input
    """

    def __init__(self, in_channels, out_channels, mask_usage, encoder, kernel_size=3, order='gcr', num_groups=8,
                 padding=1, padding_mode="zeros"):
        super(DoubleConv, self).__init__()
        if encoder:
            # we're in the encoder path
            conv1_in_channels = in_channels
            conv1_out_channels = out_channels // 2
            if conv1_out_channels < in_channels:
                conv1_out_channels = in_channels
            conv2_in_channels, conv2_out_channels = conv1_out_channels, out_channels
        else:
            # we're in the decoder path, decrease the number of channels in the 1st convolution
            conv1_in_channels, conv1_out_channels = in_channels, out_channels
            conv2_in_channels, conv2_out_channels = out_channels, out_channels
        # conv1
        self.add_module('SingleConv1',
                        SingleConv(conv1_in_channels, conv1_out_channels, mask_usage, kernel_size, order,
                                   num_groups,
                                   padding=padding, padding_mode=padding_mode))
        # conv2
        self.add_module('SingleConv2',
                        SingleConv(conv2_in_channels, conv2_out_channels, mask_usage, kernel_size, order,
                                   num_groups,
                                   padding=padding, padding_mode=padding_mode))

    def forward(self, x, mask=None):
        for module in self:
            x, mask = module(x, mask)
        return x, mask


###################################################
#           Encoder / Decoder blocks
###################################################

class Encoder(nn.Module):
    """
    A single module from the encoder path consisting of the optional max
    pooling layer (one may specify the MaxPool kernel_size to be different
    than the standard (2,2,2), e.g. if the volumetric data is anisotropic)
    (make sure to use complementary scale_factor in the decoder path) followed by
    a DoubleConv module.
    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        mask_usage: (str) what it should do if given mask
        conv_kernel_size (int or tuple): size of the convolving kernel
        apply_pooling (bool): if True use MaxPool3d before DoubleConv
        pool_kernel_size (int or tuple): the size of the window
        pool_type (str): pooling layer: 'max' or 'avg'
        basic_module(nn.Module): either ResNetBlock or DoubleConv
        conv_layer_order (string): determines the order of layers
            in `DoubleConv` module. See `DoubleConv` for more info.
        num_groups (int): number of groups for the GroupNorm
        padding (int or tuple): add zero-padding added to all three sides of the input
    """

    def __init__(self, in_channels, out_channels, mask_usage, conv_kernel_size=3, apply_pooling=True,
                 pool_kernel_size=2, pool_type='max', basic_module=DoubleConv, conv_layer_order='gcr',
                 num_groups=8, padding=1, padding_mode="constant"):
        super(Encoder, self).__init__()
        assert pool_type in ['max', 'avg']
        self.mask_usage = mask_usage
        if apply_pooling:
            if pool_type == 'max':
                self.pooling = MaskedMaxPool3d(kernel_size=pool_kernel_size, ceil_mode=True)
            else:
                self.pooling = MaskedMeanPool3d(kernel_size=pool_kernel_size)
        else:
            self.pooling = None

        self.basic_module = basic_module(in_channels, out_channels,
                                         mask_usage,
                                         encoder=True,
                                         kernel_size=conv_kernel_size,
                                         order=conv_layer_order,
                                         num_groups=num_groups,
                                         padding=padding,
                                         padding_mode=padding_mode)

    def forward(self, x, mask=None):
        if self.pooling is not None:
            x, mask = self.pooling(x, mask)  # do a partial pooling if a mask is given (propagate or partial)
        x, mask = self.basic_module(x, mask)
        return x, mask


class Decoder(nn.Module):
    """
    A single module for decoder path consisting of the upsampling layer
    (either learned ConvTranspose3d or nearest neighbor interpolation)
    followed by a basic module (DoubleConv or ExtResNetBlock).
    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        conv_kernel_size (int or tuple): size of the convolving kernel
        scale_factor (tuple): used as the multiplier for the image H/W/D in
            case of nn.Upsample or as stride in case of ConvTranspose3d, must reverse the MaxPool3d operation
            from the corresponding encoder
        basic_module(nn.Module): either ResNetBlock or DoubleConv
        conv_layer_order (string): determines the order of layers
            in `DoubleConv` module. See `DoubleConv` for more info.
        num_groups (int): number of groups for the GroupNorm
        padding (int or tuple): add zero-padding added to all three sides of the input
        upsample (bool): should the input be upsampled
    """

    def __init__(self, in_channels, out_channels, mask_usage, conv_kernel_size=3, scale_factor=(2, 2, 2),
                 basic_module=DoubleConv, conv_layer_order='gcr', num_groups=8, mode='nearest', padding=1,
                 upsample=True, conv_padding_mode="zeros"):
        super(Decoder, self).__init__()

        if upsample:
            if basic_module == DoubleConv:
                # if DoubleConv is the basic_module use interpolation for upsampling and concatenation joining
                self.upsampling = InterpolateUpsampling(mode=mode)
                # concat joining
                self.joining = partial(self._joining, concat=True)
            else:
                # if basic_module=ExtResNetBlock use transposed convolution upsampling and summation joining
                self.upsampling = TransposeConvUpsampling(in_channels=in_channels, out_channels=out_channels,
                                                          kernel_size=conv_kernel_size, scale_factor=scale_factor)
                # sum joining
                self.joining = partial(self._joining, concat=False)
                # adapt the number of in_channels for the ExtResNetBlock
                in_channels = out_channels
        else:
            # no upsampling
            self.upsampling = NoUpsampling()
            # concat joining
            self.joining = partial(self._joining, concat=True)

        self.basic_module = basic_module(in_channels, out_channels,
                                         mask_usage=mask_usage,
                                         encoder=False,
                                         kernel_size=conv_kernel_size,
                                         order=conv_layer_order,
                                         num_groups=num_groups,
                                         padding=padding,
                                         padding_mode=conv_padding_mode,
                                         )

    def forward(self, encoder_features, x, mask=None):
        x = self.upsampling(encoder_features=encoder_features, x=x)
        x = self.joining(encoder_features, x)
        x, mask = self.basic_module(x, mask)
        return x, mask

    @staticmethod
    def _joining(encoder_features, x, concat):
        if concat:
            return torch.cat((encoder_features, x), dim=1)
        else:
            return encoder_features + x


###################################################
#             Instantiation functions
###################################################

def create_encoders(in_channels, f_maps, basic_module, conv_kernel_size, conv_padding, layer_order, num_groups,
                    pool_kernel_size, conv_padding_mode, mask_usage):
    # create encoder path consisting of Encoder modules. Depth of the encoder is equal to `len(f_maps)`
    encoders = []
    for i, out_feature_num in enumerate(f_maps):
        if i == 0:
            encoder = Encoder(in_channels, out_feature_num,
                              mask_usage=mask_usage,
                              apply_pooling=False,  # skip pooling in the first encoder
                              basic_module=basic_module,
                              conv_layer_order=layer_order,
                              conv_kernel_size=conv_kernel_size,
                              num_groups=num_groups,
                              padding=conv_padding,
                              padding_mode=conv_padding_mode)
        else:
            # TODO: adapt for anisotropy in the data, i.e. use proper pooling kernel
            #  to make the data isotropic after 1-2 pooling operations
            encoder = Encoder(f_maps[i - 1], out_feature_num,
                              mask_usage=mask_usage,
                              basic_module=basic_module,
                              conv_layer_order=layer_order,
                              conv_kernel_size=conv_kernel_size,
                              num_groups=num_groups,
                              pool_kernel_size=pool_kernel_size,
                              padding=conv_padding,
                              padding_mode=conv_padding_mode)

        encoders.append(encoder)

    return nn.ModuleList(encoders)


def create_decoders(f_maps, basic_module, conv_kernel_size, conv_padding, layer_order, num_groups, upsample,
                    conv_padding_mode, mask_usage):
    # create decoder path consisting of the Decoder modules.
    # The length of the decoder list is equal to `len(f_maps) - 1`
    decoders = []
    reversed_f_maps = list(reversed(f_maps))
    for i in range(len(reversed_f_maps) - 1):
        if basic_module == DoubleConv:
            in_feature_num = reversed_f_maps[i] + reversed_f_maps[i + 1]
        else:
            in_feature_num = reversed_f_maps[i]

        out_feature_num = reversed_f_maps[i + 1]
        # TODO: if non-standard pooling was used, make sure to use correct striding for transpose conv
        # currently strides with a constant stride: (2, 2, 2)
        _upsample = True
        if i == 0:
            # upsampling can be skipped only for the 1st decoder, afterwards it should always be present
            _upsample = upsample

        decoder = Decoder(in_feature_num, out_feature_num,
                          mask_usage=mask_usage,
                          basic_module=basic_module,
                          conv_layer_order=layer_order,
                          conv_kernel_size=conv_kernel_size,
                          num_groups=num_groups,
                          padding=conv_padding,
                          upsample=_upsample,
                          conv_padding_mode=conv_padding_mode)
        decoders.append(decoder)
    return nn.ModuleList(decoders)


def create_conv(in_channels, out_channels, kernel_size, order, num_groups, padding, padding_mode, mask_usage="none"):
    """
    Create a list of modules with together constitute a single conv layer with non-linearity
    and optional batchnorm/groupnorm.
    Args:
        mask_usage: (str) Indicate how the module handles the optionally given filter
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        kernel_size(int or tuple): size of the convolving kernel
        order (string): order of things, e.g.
            'cr' -> conv + ReLU
            'gcr' -> groupnorm + conv + ReLU
            'cl' -> conv + LeakyReLU
            'ce' -> conv + ELU
            'bcr' -> batchnorm + conv + ReLU
            'pr' -> PartialConv + ReLU
        num_groups (int): number of groups for the GroupNorm
        padding (int or tuple): add zero-padding added to all three sides of the input
        padding_mode: type of padding
    Return:
        list of tuple (name, module)
    """
    assert 'c' in order, "Conv layer MUST be present"
    assert order[0] not in 'rle', 'Non-linearity cannot be the first operation in the layer'

    modules = []
    for i, char in enumerate(order):
        if char == 'r':
            if mask_usage in ["propagate", "partial"]:
                modules.append(('PartialReLU', MaskedReLU(inplace=False)))
            else:
                modules.append(('ReLU', nn.ReLU(inplace=False)))
        elif char == 'l':
            if mask_usage in ["propagate", "partial"]:
                raise NotImplementedError("Didn't implement partial version of LeakyReLU")
            else:
                modules.append(('LeakyReLU', nn.LeakyReLU(inplace=True)))
        elif char == 'e':
            if mask_usage in ["propagate", "partial"]:
                raise NotImplementedError("Didn't implement partial version of ELU")
            else:
                modules.append(('ELU', nn.ELU(inplace=True)))
        elif char == 'c':
            # add learnable bias only in the absence of batchnorm/groupnorm
            bias = not ('g' in order or 'b' in order)
            if mask_usage == "partial":
                conv3d = MyPartialConv3d(in_channels, out_channels, kernel_size, bias=bias, padding=padding,
                                         padding_mode=padding_mode)
                modules.append(('PartialConv', conv3d))
            elif mask_usage == "propagate":
                conv3d = MaskedConv3d(in_channels, out_channels, kernel_size, bias=bias, padding=padding,
                                      padding_mode=padding_mode)
                modules.append(('MyConv', conv3d))
            else:
                conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias, padding=padding,
                                   padding_mode=padding_mode)
                modules.append(('conv', conv3d))
        elif char == 'g':
            is_before_conv = i < order.index('c')
            if is_before_conv:
                num_channels = in_channels
            else:
                num_channels = out_channels

            # use only one group if the given number of groups is greater than the number of channels
            if num_channels < num_groups:
                num_groups = 1
            assert num_channels % num_groups == 0, f'Expected number of channels in input to be divisible by ' \
                                                   f'num_groups. num_channels={num_channels}, num_groups={num_groups} '
            if mask_usage in ["propagate", "partial"]:
                modules.append(
                    ('PartialGroupNorm', MaskedGroupNorm3d(num_groups=num_groups, num_channels=num_channels)))
            else:
                modules.append(('GroupNorm', nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)))
        elif char == 'b':
            if mask_usage in ["propagate", "partial"]:
                raise NotImplementedError("BatchNorm3d is not implemented in partial version yet")
            is_before_conv = i < order.index('c')
            if is_before_conv:
                modules.append(('batchNorm', nn.BatchNorm3d(in_channels)))
            else:
                modules.append(('batchNorm', nn.BatchNorm3d(out_channels)))
        else:
            raise ValueError(f"Unsupported layer type '{char}'. MUST be one of ['b', 'g', 'r', 'l', 'e', 'c']")
    return modules


def make_sequential(num_channels, channel_dims):
    """
    define a sequential module of 1D-convolutions given specified dimensions
    Args:
        num_channels: number of input channels
        channel_dims: number of intermediate channels
    Returns:
        a Module with convolutions
    """
    conv3d = torch.nn.Conv3d(num_channels * 3, channel_dims[0], kernel_size=1)
    relu = torch.nn.ReLU()
    layer_list = [conv3d, relu]
    for i in range(1, len(channel_dims)):
        layer_list.append(
            torch.nn.Conv3d(channel_dims[i - 1], channel_dims[i], kernel_size=1)
        )
        layer_list.append(torch.nn.ReLU())
    layer_list.append(
        torch.nn.Conv3d(channel_dims[-1], num_channels, kernel_size=1, bias=False)
    )
    return torch.nn.Sequential(*layer_list)


def number_of_features_per_level(init_channel_number, num_levels):
    return [init_channel_number * 2 ** k for k in range(num_levels)]
