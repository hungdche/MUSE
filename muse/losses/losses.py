import torch
import torch.nn as nn

from muse.losses.lie_algebra import *
from muse.utils.transformation import trans_4x4_to_xyz_euler, xyz_euler_to_trans_4x4


def compute_LDL_from_alpha(alpha, output_dim):
    l, d = alpha[:, :, :-output_dim], alpha[:, :, -output_dim:]
    D = torch.eye(d.shape[-1]).expand(
        d.shape[0], d.shape[1], -1, -1
    ).float().cuda() * torch.exp(d).unsqueeze(-1)
    L = torch.eye(d.shape[-1]).expand(d.shape[0], d.shape[1], -1, -1).float().cuda()
    indices = torch.tril_indices(output_dim, output_dim, -1).cuda()
    L[:, :, indices[0], indices[1]] = l
    return L, D


def compute_mean_alpha_from_output(output, predict="zero_mean"):
    """return alpha, mean"""
    output = output.float()  # Nx27 or Nx21 if zero mean
    if predict == "error" or predict == "gt":
        mean = output[:, :, :6].view(-1, 6)
        mean = se3_exp(mean)
        mean = mean.view(output.shape[0], output.shape[1], 4, 4)
        return output[:, :, 6:], mean
    elif predict == "mean_only_gt" or predict == "mean_only_error":
        mean = output.view(-1, 6)
        mean = se3_exp(mean)
        mean = mean.view(output.shape[0], output.shape[1], 4, 4)
        return None, mean
    else:
        return output, torch.zeros_like(output[:, :, :6])


def SmoothLoss(output, target_traj, predict="zero_mean"):
    alpha, mean = compute_mean_alpha_from_output(output, predict)
    mean = trans_4x4_to_xyz_euler(mean).float()
    target_traj = trans_4x4_to_xyz_euler(target_traj).float()
    # target_grad = torch.gradient(target_traj, dim=1)[0]
    # output_grad = torch.gradient(mean, dim=1)[0]
    target_grad = torch.diff(target_traj, dim=1)
    output_grad = torch.diff(mean, dim=1)
    return torch.nn.functional.mse_loss(output_grad, target_grad)


def DICELoss(
    output, est_traj, gt_traj, output_dim, predict="zero_mean", validation=False
):
    """
    @param output: Nx27 or Nx21 if zero mean, output from the model
    @param est_traj: Nx4x4, estimated trajectory from the dataset
    @param gt_traj: Nx4x4, ground truth trajectory from the dataset
    @param output_dim: int, number of output dimensions, usually 6: xyzrpy
    @param zero_mean: bool, set to true if want to predict zero mean gaussian distribution
    @param predict_gt: bool, set to true if want to predict ground truth traj as mean
    """
    alpha, mean = compute_mean_alpha_from_output(output, predict)
    if predict == "zero_mean":
        e = se3_error_batch(
            gt_traj, est_traj
        )  # convert to se3 Lie algebra (6D) for loss computation
    elif predict == "error":
        # e = se3_error_batch(gt_traj, mean @ est_traj)
        e = se3_error_batch(gt_traj, est_traj) - output[:, :, :6]
    else:
        e = se3_error_batch(gt_traj, mean)
    L, D = compute_LDL_from_alpha(alpha, output_dim)

    d = alpha[:, :, -output_dim:]
    reg = d.norm(2, dim=1).mean()

    acc_measure = (
        (
            e.unsqueeze(-1).mT
            @ torch.linalg.inv_ex(L @ D @ L.mT, check_errors=True)[0]
            @ e.unsqueeze(-1)
        )
        .squeeze()
        .mean()
    )
    conf_measure = d.sum(2).mean()
    error = acc_measure + conf_measure

    return reg, error, acc_measure, conf_measure


# See Peretroukhin et al. (ICRA 2018)
class SE3GeodesicLossFn(torch.autograd.Function):
    @staticmethod
    def forward(self, input, target_T_inv, precision):
        self.save_for_backward(input, target_T_inv, precision)
        num_samples = input.size(0)

        xi_star = se3_log(target_T_inv)
        g_xi = se3_log(se3_exp(input).bmm(target_T_inv))

        loss_corr = (0.5 / num_samples) * (g_xi.mm(precision).mm(g_xi.t())).trace()
        loss_base = (0.5 / num_samples) * (
            xi_star.mm(precision).mm(xi_star.t())
        ).trace()
        loss = loss_corr - loss_base
        return input.new([loss])

    @staticmethod
    def backward(self, grad_output):
        input, target_T_inv, precision = self.saved_tensors
        batch_size = input.size(0)

        logs = se3_log(se3_exp(input).bmm(target_T_inv))
        se3_log_jacobs = se3_inv_left_jacobian(logs).bmm(se3_left_jacobian(input))

        logs = logs.view(-1, 1, 6)
        grad_losses = logs.bmm(precision.expand_as(se3_log_jacobs)).bmm(se3_log_jacobs)
        grad_loss = grad_losses.view(batch_size, 6)

        # Forward averages over batch; chain rule needs the same scaling here.
        grad_loss *= 1.0 / batch_size
        out = grad_output.expand_as(grad_loss) * grad_loss
        return out, None, None


def _assert_no_grad(variable):
    assert not variable.requires_grad, (
        "nn criterions don't compute the gradient w.r.t. targets - please "
        "mark these variables as volatile or not requiring gradients"
    )


class SE3GeodesicLoss(nn.Module):
    def __init__(self):
        super(SE3GeodesicLoss, self).__init__()

    def forward(
        self, output, est_traj, gt_traj, output_dim, precision, predict="zero_mean"
    ):
        # _, mean = compute_mean_alpha_from_output(output, predict)
        # mean = xyz_euler_to_trans_4x4(mean).float()
        mean = output[:, :, :6].view(-1, 6)
        if "gt" in predict:
            target = gt_traj.view(-1, 4, 4)
        else:
            target = (
                gt_traj.view(-1, 4, 4)
                @ torch.linalg.inv_ex(est_traj.view(-1, 4, 4), check_errors=True)[0]
            )
        _assert_no_grad(target)
        _assert_no_grad(precision)
        target_T_inv = torch.linalg.inv_ex(target, check_errors=True)[0]
        return torch.linalg.norm(mean, dim=1).mean(), SE3GeodesicLossFn.apply(
            mean, target_T_inv, precision
        )
