import torch
import torch.nn.functional as F
from torch.nn import Module

# internal
from masked_unet.utils.voxels_utils import compute_pos_weights


#################################################################################
#                                                                               #
#                               FocalLoss				  						#
#                                                            					#
#                                                                               #
#################################################################################

class FocalLoss(torch.nn.CrossEntropyLoss):
    """
    Focal loss for classification tasks on imbalanced datasets
    """

    def __init__(self, gamma, alpha=None, ignore_index=-100, reduction='none'):
        alpha = torch.Tensor(alpha) if alpha is not None else None
        super().__init__(weight=alpha, ignore_index=ignore_index, reduction='none')
        self.reduction = reduction
        self.gamma = gamma

    def forward(self, y_hat, y):
        cross_entropy = super().forward(y_hat, y)
        # Temporarily mask out ignore index to '0' for valid gather-indices input.
        # This won't contribute final loss as the cross_entropy contribution
        # for these would be zero.
        if self.gamma > 0:
            y = y * (y != self.ignore_index).long()
            input_prob = torch.gather(F.softmax(y_hat, 1), 1, y.unsqueeze(1)).squeeze(1)
            loss = torch.pow(1 - input_prob, self.gamma) * cross_entropy
        else:
            loss = cross_entropy
        if self.reduction == 'mean':
            return torch.mean(loss)
        elif self.reduction == 'sum':
            return torch.sum(loss)
        else:
            return loss


#################################################################################
#                                                                               #
#                               SwappedLabelsLoss 		  						#
#               Compute a loss before and after a label swap                	#
#                                                                               #
#################################################################################


class SwappedLabelsLoss(Module):
    """ Compute the given loss then swap two labels and return the best mean loss for each item """

    def __init__(self, loss_fn, swp_labels, choose_min=True):
        super().__init__()
        self.sort_fn = torch.le if choose_min else torch.ge
        self.loss_fn = loss_fn
        self.swp_idx = torch.Tensor(swp_labels).int()
        assert len(swp_labels) == 2, "should give two swapping indexes"

    def forward(self, y_hat, y):
        # 1. compute first loss
        l1 = self.loss_fn(y_hat, y)
        # 2. swap labels in target
        swap_target = y.clone()
        swap_target[torch.eq(y, self.swp_idx[0])] = self.swp_idx[1]
        swap_target[torch.eq(y, self.swp_idx[1])] = self.swp_idx[0]
        # 3. compute second loss
        l2 = self.loss_fn(y_hat, swap_target)
        # 4. compute boolean array comparing item-wise losses
        bool_idx = self.sort_fn(l1.view(l1.size(0), -1).mean(1), l2.view(l2.size(0), -1).mean(1))
        bool_idx = bool_idx.view(-1, *(1,) * (l1.ndim - 1)).expand(l1.shape)
        # 5. select index of minimal element-wise loss
        out = torch.where(condition=bool_idx, input=l1, other=l2)
        return out


#################################################################################
#                                                                               #
#                               MaskedMeanLoss			  						#
#               Compute a loss then compute its masked mean   					#
#                                                                               #
#################################################################################


class MaskedMeanLoss(Module):
    """ Compute an item-wise mean loss only where the mask is computed using label_mask on target data """

    def __init__(self, loss_fn, label_mask):
        super().__init__()
        self.loss_fn = loss_fn
        self.label_mask = label_mask

    def forward(self, y_hat, y):
        # 1. define a mask
        mask = (y != self.label_mask)
        tot_mask = mask.view(mask.size(0), -1).sum(1)
        # 2. remove mask values from target
        y_strip = y.clone()
        y_strip[y > self.label_mask] -= 1
        # 3. compute the masked loss
        masked_loss = self.loss_fn(y_hat, y_strip) * mask
        # 4. compute the masked mean
        mean_loss = masked_loss.view(masked_loss.size(0), -1).sum(1) / tot_mask
        return mean_loss


#################################################################################
#                                                                               #
#                               ChannelSubsetLoss				  				#
#           Compute a loss on a subset of its channels and labels               #
#                                                                               #
#################################################################################


class ChannelSubsetLoss(Module):
    """ Computes a loss after selecting from prediction all the channels of interest """

    def __init__(self, loss_fn, interest_channels=None):
        super().__init__()
        self.loss_fn = loss_fn
        self.channels = torch.Tensor(interest_channels).long()

    def forward(self, y_hat, y):
        strip_preds = y_hat[:, self.channels]
        return self.loss_fn(strip_preds, y)


#################################################################################
#                                                                               #
#                               ClassBalancedLoss				  				#
#           Compute with balancing with the occurrence of each class            #
#                                                                               #
#################################################################################

class ClassBalancedLoss(Module):
    """ Computes the Mean loss pondered by the quantity of each expected class """

    def __init__(self, loss_fn, alpha=1.):
        super().__init__()
        self.loss_fn = loss_fn
        self.alpha = alpha

    def forward(self, y_hat, y):
        loss = self.loss_fn(y_hat, y)  # [N,...]
        N, C = y_hat.shape[:2]
        # compute class representation
        cls_repr_y = torch.stack([torch.bincount(t.view(-1), minlength=C) for t in y])  # [N,C]
        cls_repr_yhat = torch.stack([torch.bincount(t.view(-1), minlength=C) for t in y_hat.argmax(dim=1)])  # [N,C]
        weights = ((cls_repr_y - cls_repr_yhat) / (cls_repr_y + cls_repr_yhat)) ** 2  # [0: no diff, 1: big diff]
        weights = compute_pos_weights(1.0001 - weights, alpha=self.alpha)  # [N,C]
        # weights = compute_pos_weights(cls_repr_y, alpha=self.alpha).view(N, C)  # [N,C]
        if loss.shape == y.shape:
            local_weights = torch.gather(input=weights, dim=1, index=y.view(N, -1)).view(y.shape)
            loss = torch.mul(loss, local_weights)  # [N,C,...]
        elif loss.shape == y_hat.shape:
            loss = (weights.view(N, C, 1) * loss.view(N, C, -1)).view(loss.shape)
        else:
            raise ValueError(f"Expected non reduced loss, got {loss.shape}")
        return loss


#################################################################################
#                                                                               #
#                                   UnetLoss				  					#
#                   The custom loss I want to use for the Unet                  #
#                                                                               #
#################################################################################


class UnetLoss(Module):
    """ Custom Loss tailored for our Unet usage: flip labels and select subset of prediction """

    def __init__(self, gamma, weights=None, label_mask=None, interest_channels=None, swap_labels=None):
        super().__init__()
        loss = FocalLoss(alpha=weights, gamma=gamma, reduction="none")
        if interest_channels is not None:
            loss = ChannelSubsetLoss(loss, interest_channels=interest_channels)
        if label_mask is not None:
            loss = MaskedMeanLoss(loss, label_mask=label_mask)
        if swap_labels is not None:
            loss = SwappedLabelsLoss(loss, swp_labels=swap_labels)
        self.loss = loss

    def forward(self, y_hat, y):
        """
        Args:
            y_hat: Tensor (N,C,...)
            y: Tensor (N,...)
        Returns: Tensor (N,...) the best focal loss for each item
        an index might be ignored.
        """
        return self.loss(y_hat, y)



##################################################
#                                                #
#               List of Losses                   #
#                                                #
##################################################


LOSSES = {
    "focalloss": FocalLoss,
    "swappedlabelsloss": SwappedLabelsLoss,
    "maskedmeanloss": MaskedMeanLoss,
    "channelsubsetloss": ChannelSubsetLoss,
    "classbalancedloss": ClassBalancedLoss,
    "unetloss": UnetLoss,
}


def get_loss(config):
    """
    Retrieve Loss function from configuration dict
    Args:
        config: dict containing the loss parameters
    Returns:
        A loss function
    """
    if config is None:
        return None
    cls = config.pop("cls").lower()
    if config.get("loss_fn"):
        sub_loss = get_loss(config.pop("loss_fn"))
        loss = LOSSES[cls](loss_fn=sub_loss, **config)
    else:
        loss = LOSSES[cls](**config)
    return loss
