import torch
from muse.losses.losses import se3_error_batch

def covariance_matrix_log(A: torch.Tensor) -> torch.Tensor:
    """
    Compute the matrix logarithm of a batch of symmetric positive definite covariance matrices A.
    
    Parameters:
        A (torch.Tensor): A batch of symmetric positive definite covariance matrices of shape (N, 6, 6).
    
    Returns:
        torch.Tensor: The matrix logarithm of A, with the same shape (N, 6, 6).
    """
    # Perform batched eigen-decomposition
    eigvals, eigvecs = torch.linalg.eigh(A)
    
    # Ensure all eigenvalues are positive
    if (eigvals <= 0).any():
        raise ValueError("Matrix logarithm is undefined for non-positive eigenvalues.")
    
    # Compute the logarithm of the eigenvalues element-wise
    log_eigvals = torch.log(eigvals)
    
    # Construct a batch of diagonal matrices from the log eigenvalues
    log_diag = torch.diag_embed(log_eigvals)
    
    # Reconstruct the matrix logarithm for each covariance matrix in the batch
    log_A = eigvecs @ log_diag @ eigvecs.transpose(-1, -2)
    return log_A

def compute_rmse(est_traj: torch.Tensor, gt_traj: torch.Tensor) -> torch.Tensor:
    """
    Compute the Root Mean Squared Error (RMSE) between the estimated and ground truth trajectories.

    Parameters:
        est_traj (torch.Tensor): Nx4x4 tensor representing the estimated poses.
        gt_traj (torch.Tensor): Nx4x4 tensor representing the ground truth poses.

    Returns:
        torch.Tensor: The RMSE value (a scalar).
    """
    # Extract translation components (first 3 elements of the last column)
    est_trans = est_traj[:, :3, -1]
    gt_trans = gt_traj[:, :3, -1]

    # Compute the difference and the MSE
    error = est_trans - gt_trans
    mse = torch.mean(torch.square(error))
    # print(error[0])
    return torch.sqrt(mse)

def compute_batch_rmse(est_traj: torch.Tensor, gt_traj: torch.Tensor) -> torch.Tensor:
    """
    Compute the mean RMSE over a batch of trajectories.

    Parameters:
        est_traj (torch.Tensor): B x N x 4 x 4 tensor of estimated poses.
        gt_traj (torch.Tensor): B x N x 4 x 4 tensor of ground truth poses.

    Returns:
        torch.Tensor: Mean RMSE across the batch (a scalar).
    """
    # Extract translation components: B x N x 3
    est_trans = est_traj[:, :, :3, -1]
    gt_trans = gt_traj[:, :, :3, -1]

    # Compute squared error: B x N x 3
    error = est_trans - gt_trans
    squared_error = torch.square(error)

    # Compute MSE per batch: B
    mse_per_batch = torch.mean(squared_error, dim=[1, 2])  # Mean over N and 3 (xyz)

    # RMSE per batch
    rmse_per_batch = torch.sqrt(mse_per_batch)

    # Mean RMSE across the batch
    return torch.mean(rmse_per_batch)

def compute_batch_geodesic_loss(
    est_traj: torch.Tensor, 
    gt_traj: torch.Tensor, 
    eps: float = 1e-10, 
    reduction: str = "mean"
) -> torch.Tensor:
    """
    Compute geodesic loss over a batch of trajectories.

    Parameters:
        est_traj (torch.Tensor): B x N x 4 x 4 tensor of estimated poses.
        gt_traj (torch.Tensor): B x N x 4 x 4 tensor of ground truth poses.
        eps (float): Small constant to avoid numerical instability in arccos.
        reduction (str): 'none', 'mean', or 'sum'.

    Returns:
        torch.Tensor: Geodesic loss (scalar if reduction is 'mean' or 'sum').
    """
    # Extract rotation matrices: B x N x 3 x 3
    est_rot = est_traj[:, :, :3, :3]
    gt_rot = gt_traj[:, :, :3, :3]

    # Compute R_diff = est_rot @ gt_rot^T
    R_diffs = est_rot @ gt_rot.transpose(-1, -2)

    # Compute trace and geodesic distance: arccos((trace(R) - 1) / 2)
    traces = R_diffs.diagonal(dim1=-2, dim2=-1).sum(-1)  # shape: B x N
    dists = torch.acos(torch.clamp((traces - 1) / 2, -1 + eps, 1 - eps))  # B x N

    if reduction == "none":
        return dists  # shape: B x N
    elif reduction == "mean":
        return dists.mean()  # scalar
    elif reduction == "sum":
        return dists.sum()  # scalar
    else:
        raise ValueError(f"Invalid reduction type: {reduction}. Expected 'none', 'mean', or 'sum'.")


def compute_geodesic_loss(est_traj: torch.Tensor, gt_traj: torch.Tensor, eps: float = 1e-10, reduction: str = "mean") -> torch.Tensor:
    """
    Compute the geodesic loss between the estimated and ground truth trajectories.

    Parameters:
        est_traj (torch.Tensor): Nx4x4 tensor representing the estimated poses.
        gt_traj (torch.Tensor): Nx4x4 tensor representing the ground truth poses.
        eps (float): Small constant to avoid numerical issues with arccos. Default is 1e-7.
        reduction (str): Reduction type: 'none', 'mean', or 'sum'. Default is "mean".

    Returns:
        torch.Tensor: The computed geodesic loss.

    Reference:
        https://github.com/airalcorn2/pytorch-geodesic-loss
    """
    # Extract the rotation matrices (first 3x3 block)
    est_rot = est_traj[:, :3, :3]
    gt_rot = gt_traj[:, :3, :3]

    # Compute the relative rotation differences: R_diff = est_rot @ (gt_rot)^T
    R_diffs = est_rot @ gt_rot.transpose(-1, -2)
    traces = R_diffs.diagonal(dim1=-2, dim2=-1).sum(-1)
    dists = torch.acos(torch.clamp((traces - 1) / 2, -1 + eps, 1 - eps))

    if reduction == "none":
        return dists
    elif reduction == "mean":
        return dists.mean()
    elif reduction == "sum":
        return dists.sum()
    else:
        raise ValueError(f"Invalid reduction type: {reduction}. Expected 'none', 'mean', or 'sum'.")

def angle_difference_torch(a, b):
    diff = a - b
    return (diff + torch.pi) % (2 * torch.pi) - torch.pi

def compute_nll(est_traj: torch.Tensor, error_cov: torch.Tensor, gt_traj: torch.Tensor) -> torch.Tensor:
    """
    Compute the negative log likelihood (NLL) loss given the estimated trajectory, error covariance,
    and ground truth trajectory.

    Parameters:
        est_traj (torch.Tensor): BxNx4x4 tensor representing the estimated poses.
        error_cov (torch.Tensor): BxNx6x6 tensor representing the error covariance.
        gt_traj (torch.Tensor): BxNx4x4 tensor representing the ground truth poses.

    Returns:
        torch.Tensor: The computed NLL loss.
    """
    error_cov = error_cov + 1e-6 * torch.eye(6, device=error_cov.device).expand(error_cov.shape[0], error_cov.shape[1], 6, 6)

    e = se3_error_batch(gt_traj, est_traj)
    
    acc_measure = (e.unsqueeze(-1).mT @ torch.linalg.inv_ex(error_cov)[0] @ e.unsqueeze(-1)).squeeze().mean() 
    conf_measure = torch.log(torch.linalg.det(error_cov)).mean()
    nll_loss = acc_measure + conf_measure
    return nll_loss, acc_measure, conf_measure