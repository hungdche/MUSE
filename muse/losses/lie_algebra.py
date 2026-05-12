import torch
from scipy.spatial.transform import Rotation as R
import numpy as np

global EPS
EPS = 1e-6


def skew(v):
    """Returns the skew-symmetric matrix of a 3D vector"""
    zero = torch.zeros_like(v[..., 0], device=v.device)
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    skew = torch.stack(
        [
            torch.stack([zero, -vz, vy], dim=-1),
            torch.stack([vz, zero, -vx], dim=-1),
            torch.stack([-vy, vx, zero], dim=-1),
        ],
        dim=-2,
    )
    return skew


def batched_skew(v):  # [N, 3]
    zero = torch.zeros_like(v[:, 0])
    K = torch.stack(
        [
            torch.stack([zero, -v[:, 2], v[:, 1]], dim=1),
            torch.stack([v[:, 2], zero, -v[:, 0]], dim=1),
            torch.stack([-v[:, 1], v[:, 0], zero], dim=1),
        ],
        dim=1,
    )
    return K  # [N, 3, 3]


def adjoint_se3_torch(xi):
    """
    Compute the adjoint operator (Lie algebra) of se(3) twist.
    Input:
        xi: (..., 4,4) twist vector [v, w] in se(3)
    Output:
        (..., 6, 6) adjoint matrix of xi in the Lie algebra
    """
    R = xi[..., :3, :3]  # linear
    T = xi[..., :3, 3]  # angular

    return torch.cat(
        [
            torch.cat([R, skew(T) @ R], dim=-1),
            torch.cat([torch.zeros_like(R), R], dim=-1),
        ],
        dim=-2,
    )


def so3_wedge(phi):
    # Returns Nx3x3 tensor with each 1x3 row vector in phi wedge'd

    Phi = phi.new(phi.size(0), 3, 3).zero_()

    Phi[:, 0, 1] = -phi[:, 2]
    Phi[:, 1, 0] = phi[:, 2]
    Phi[:, 0, 2] = phi[:, 1]
    Phi[:, 2, 0] = -phi[:, 1]
    Phi[:, 1, 2] = -phi[:, 0]
    Phi[:, 2, 1] = phi[:, 0]
    return Phi


def so3_vee(Phi):
    # Returns Nx3 tensor with each 3x3 lie algebra element converted to a 1x3 coordinate vector
    phi = Phi.new(Phi.size(0), 3).zero_()
    phi[:, 0] = Phi[:, 2, 1]
    phi[:, 1] = Phi[:, 0, 2]
    phi[:, 2] = Phi[:, 1, 0]
    return phi


def batch_trace(R):
    # Takes in Nx3x3, computes trace of each 3x3 matrix, outputs Nx1 vector with traces
    I = R.new(3, 3).zero_()
    I[0, 0] = I[1, 1] = I[2, 2] = 1.0
    return (
        (R * I.expand_as(R))
        .sum(1, keepdim=True)
        .sum(2, keepdim=True)
        .view(R.size(0), -1)
    )


def batch_outer_prod(vecs):
    # Input: NxD vectors
    # Output: NxDxD outer products
    N = vecs.size(0)
    D = vecs.size(1)
    return vecs.unsqueeze(2).expand(N, D, D) * vecs.unsqueeze(1).expand(N, D, D)


import numpy as np


def so3_log(R):
    # input: R Lx3x3
    # output: log(R) Lx3

    batch_size = R.size(0)

    # The rotation axis (not unit-length) is given by
    axes = R.new(batch_size, 3).zero_()

    axes[:, 0] = R[:, 2, 1] - R[:, 1, 2]
    axes[:, 1] = R[:, 0, 2] - R[:, 2, 0]
    axes[:, 2] = R[:, 1, 0] - R[:, 0, 1]

    # The sine of the rotation angle is half the norm of the axis
    # This does not work well??
    # sin_angles = 0.5 * vec_norms(axes)
    # angles = torch.atan2(sin_angles, cos_angles)

    # The cosine of the rotation angle is related to the trace of C

    # NOTE: clamp ensures that we don't get any nan's due to out of range numerical errors
    angles = torch.acos((0.5 * batch_trace(R) - 0.5).clamp(-1 + EPS, 1 - EPS))
    sin_angles = torch.sin(angles).clamp_min(EPS)

    # If angle is close to zero, use first-order Taylor expansion
    small_angles_mask = angles.lt(EPS).view(-1)
    small_angles_num = small_angles_mask.sum()

    # This tensor is used to extract the 3x3 R's that correspond to small angles
    small_angles_indices = small_angles_mask.nonzero().squeeze()

    if small_angles_num == 0:
        # Regular log
        ax_sin = axes / sin_angles.expand_as(axes)
        logs = 0.5 * angles.expand_as(ax_sin) * ax_sin

    elif small_angles_num == batch_size:
        # Small angle Log
        I = R.new(3, 3).zero_()
        I[0, 0] = I[1, 1] = I[2, 2] = 1.0
        I = I.expand(batch_size, 3, 3)  # I is now batch_sizex3x3
        logs = so3_vee(R - I)
    else:
        # Some combination of both
        I = R.new(3, 3).zero_()
        I[0, 0] = I[1, 1] = I[2, 2] = 1.0
        I = I.expand(small_angles_num, 3, 3)  # I is now small_angles_numx3x3

        ax_sin = axes / sin_angles.expand_as(axes)
        logs = 0.5 * angles.expand_as(ax_sin) * ax_sin

        small_logs = so3_vee(R[small_angles_indices] - I)
        logs[small_angles_indices] = small_logs

    return logs


def so3_exp_batch(phi):  # [N, 3]
    theta = torch.norm(phi, dim=1, keepdim=True)  # [N, 1]
    K = batched_skew(phi)
    I = torch.eye(3, device=phi.device).unsqueeze(0)  # [1, 3, 3]
    theta_expand = theta.unsqueeze(-1)  # [N, 1, 1]

    sin_term = torch.sin(theta) / theta.clamp_min(EPS)
    cos_term = (1 - torch.cos(theta)) / (theta**2).clamp_min(EPS)

    sin_term[theta < 1e-5] = 1.0
    cos_term[theta < 1e-5] = 0.5

    R = I + sin_term[:, None] * K + cos_term[:, None] * torch.bmm(K, K)
    return R  # [N, 3, 3]


def so3_exp(phi):
    # input: phi Nx3
    # output: perturbation Nx3x3

    if phi.dim() < 2:
        phi = phi.unsqueeze(0)

    batch_size = phi.size(0)

    # Take the norms of each row
    angles = vec_norms(phi)

    I = phi.new(3, 3).zero_()
    I[0, 0] = I[1, 1] = I[2, 2] = 1.0
    I = I.expand(batch_size, 3, 3)  # I is now num_samplesx3x3

    # If angle is close to zero, use first-order Taylor expansion
    small_angles_mask = angles.lt(EPS).view(-1)
    small_angles_num = small_angles_mask.sum()
    small_angles_indices = small_angles_mask.nonzero().squeeze()

    if small_angles_num == batch_size:
        # Taylor expansion
        I = I.expand(batch_size, 3, 3)
        phi_w = so3_wedge(phi)
        return I + phi_w

    axes = phi / angles.expand(batch_size, 3)
    s = torch.sin(angles)
    c = torch.cos(angles)

    # This piece of magic multiplies each 3x3 matrix by each element in c

    c = c.view(-1, 1, 1).expand_as(I)
    s = s.view(-1, 1, 1).expand_as(I)

    outer_prod_axes = batch_outer_prod(axes)
    R = c * I + (1 - c) * outer_prod_axes + s * so3_wedge(axes)

    if 0 < small_angles_num < batch_size:
        I_small = I.expand(small_angles_num, 3, 3)
        phi_w = so3_wedge(phi[small_angles_indices])
        small_exp = I + phi_w
        R[small_angles_indices] = small_exp

    return R


def vec_norms(input):
    # Takes Nx3 tensor of row vectors an outputs Nx1 tensor with 2-norms of each row
    norms = input.pow(2).sum(dim=1, keepdim=True).sqrt()
    return norms


def vec_square_norms(input):
    # Takes Nx3 tensor of row vectors an outputs Nx1 tensor with squared 2-norms of each row
    sq_norms = input.pow(2).sum(dim=1, keepdim=True)
    return sq_norms


def so3_inv_left_jacobian(phi):
    """Inverse left SO(3) Jacobian (see Barfoot)."""

    angles = vec_norms(phi)
    I = phi.new(3, 3).zero_()
    I[0, 0] = I[1, 1] = I[2, 2] = 1.0
    batch_size = phi.size(0)

    # If angle is close to zero, use first-order Taylor expansion
    small_angles_mask = angles.lt(EPS).view(-1)
    small_angles_num = small_angles_mask.sum()
    small_angles_indices = small_angles_mask.nonzero().squeeze()

    if small_angles_num == batch_size:
        I = I.expand(batch_size, 3, 3)
        return I - 0.5 * so3_wedge(phi)

    axes = phi / angles.expand(batch_size, 3)
    half_angles = 0.5 * angles
    cot_half_angles = 1.0 / torch.tan(half_angles)
    I_full = I.expand(batch_size, 3, 3)  # I is now num_samplesx3x3

    # Compute outer products of the Nx3 axes vectors, and put them into a Nx3x3 tensor
    outer_prod_axes = batch_outer_prod(axes)

    # This piece of magic changes the vector so that it can multiply each 3x3 matrix of a Nx3x3 tensor
    h_a_cot_a = (half_angles * cot_half_angles).view(-1, 1, 1).expand_as(I_full)
    h_a = half_angles.view(-1, 1, 1).expand_as(I_full)
    invJ = (
        h_a_cot_a * I_full + (1 - h_a_cot_a) * outer_prod_axes - (h_a * so3_wedge(axes))
    )

    if 0 < small_angles_num < batch_size:
        I_small = I.expand(small_angles_num, 3, 3)
        small_invJ = I_small - 0.5 * so3_wedge(phi[small_angles_indices].view(-1, 3))
        invJ[small_angles_indices] = small_invJ

    return invJ


def so3_left_jacobian(phi):
    """Inverse left SO(3) Jacobian (see Barfoot)."""

    angles = vec_norms(phi)
    I = phi.new(3, 3).zero_()
    I[0, 0] = I[1, 1] = I[2, 2] = 1.0
    batch_size = phi.size(0)

    # If angle is close to zero, use first-order Taylor expansion
    small_angles_mask = angles.lt(EPS).view(-1)
    small_angles_num = small_angles_mask.sum()
    small_angles_indices = small_angles_mask.nonzero().squeeze()

    if small_angles_num == batch_size:
        I = I.expand(batch_size, 3, 3)
        return I + 0.5 * so3_wedge(phi)

    axes = phi / angles.expand(batch_size, 3)
    # Compute outer products of the Nx3 axes vectors, and put them into a Nx3x3 tensor
    outer_prod_axes = batch_outer_prod(axes)

    sin_ph = torch.sin(angles)
    cos_ph = torch.cos(angles)

    I_full = I.expand(batch_size, 3, 3)
    t1 = sin_ph / angles
    t2 = 1 - t1
    t3 = (1 - cos_ph) / angles

    t1 = t1.view(-1, 1, 1).expand_as(I_full)
    t2 = t2.view(-1, 1, 1).expand_as(I_full)
    t3 = t3.view(-1, 1, 1).expand_as(I_full)

    J = t1 * I_full + t2 * outer_prod_axes + t3 * so3_wedge(axes)

    if 0 < small_angles_num < batch_size:
        if small_angles_num == 1:
            I_small = I.expand(small_angles_num, 3, 3)
            small_J = I_small + 0.5 * so3_wedge(phi[small_angles_indices].view(1, 3))
            J[small_angles_indices] = small_J
        else:
            I_small = I.expand(small_angles_num, 3, 3)
            small_J = I_small + 0.5 * so3_wedge(phi[small_angles_indices])
            J[small_angles_indices] = small_J

    return J


def so3_to_rpy(rot):
    """Convert a rotation matrix to RPY Euler angles."""
    # Nx3x3 -> 3xN

    PI = 3.14159265358979323846

    pitch = torch.atan2(
        -rot[:, 2, 0], torch.sqrt(rot[:, 0, 0] ** 2 + rot[:, 1, 0] ** 2)
    )

    sec_pitch = 1.0 / torch.cos(pitch)
    yaw = torch.atan2(rot[:, 1, 0] * sec_pitch, rot[:, 0, 0] * sec_pitch)
    roll = torch.atan2(rot[:, 2, 1] * sec_pitch, rot[:, 2, 2] * sec_pitch)

    pospi2_mask = torch.abs(pitch - PI / 2.0).lt(EPS).view(-1)
    pospi2_angles_num = pospi2_mask.sum()
    pospi2_indices = pospi2_mask.nonzero().squeeze()

    negpi2_mask = torch.abs(pitch + PI / 2.0).lt(EPS).view(-1)
    negpi2_angles_num = negpi2_mask.sum()
    negpi2_indices = negpi2_mask.nonzero().squeeze()

    if pospi2_angles_num > 0:
        yaw[pospi2_indices] = 0.0
        roll[pospi2_indices] = torch.atan2(
            rot[pospi2_indices, 0, 1], rot[pospi2_indices, 1, 1]
        )

    if negpi2_angles_num > 0:
        yaw[pospi2_indices] = 0.0
        roll[pospi2_indices] = -torch.atan2(
            rot[pospi2_indices, 0, 1], rot[pospi2_indices, 1, 1]
        )

    return torch.cat((roll.view(-1, 1), pitch.view(-1, 1), yaw.view(-1, 1)), 1)


# ================================SE(3)====================================#
def se3_wedge(xi):
    # Returns Nx4x4 tensor with each 1x6 row vector in xi SE(3) wedge'd
    Xi = xi.new(xi.size(0), 4, 4).zero_()
    rho = xi[:, 0:3]
    phi = xi[:, 3:6]
    Phi = so3_wedge(phi)

    Xi[:, 0:3, 0:3] = Phi
    Xi[:, 0:3, 3] = rho

    return Xi


def se3_curly_wedge(xi):
    # Returns Nx4x4 tensor with each 1x6 row vector in xi SE(3) curly wedge'd
    if xi.dim() < 2:
        xi = xi.unsqueeze(0)
    batch_size = xi.size(0)
    Xi = xi.new(batch_size, 6, 6).zero_()
    rho = xi[:, 0:3]
    phi = xi[:, 3:6]
    Phi = so3_wedge(phi)
    Rho = so3_wedge(rho)

    Xi[:, 0:3, 0:3] = Phi
    Xi[:, 0:3, 3:6] = Rho
    Xi[:, 3:6, 3:6] = Phi

    return Xi


def se3_log(T):
    """Logarithmic map for SE(3)

    Computes a SE(3) tangent vector from a transformation
    matrix.

    This is the inverse operation to exp

    #input: T Nx4x4
    #output: log(T) Nx6

    """
    if T.dim() < 3:
        T = T.unsqueeze(0)

    R = T[:, 0:3, 0:3]
    t = T[:, 0:3, 3:4]
    sample_size = t.size(0)
    phi = so3_log(R)
    invl_js = so3_inv_left_jacobian(phi)
    rho = (invl_js.bmm(t)).view(sample_size, 3)
    xi = torch.cat((rho, phi), 1)

    return xi


def se3_exp(xi):
    # input: xi Nx6
    # output: T Nx4x4
    # New efficient way without having to compute Q!
    if xi.dim() < 2:
        xi = xi.unsqueeze(0)

    batch_size = xi.size(0)
    phi = vec_norms(xi[:, 3:])

    I = torch.eye(4, dtype=xi.dtype, device=xi.device)

    # If angle is close to zero, use first-order Taylor expansion
    small_angles_mask = phi.lt(EPS).view(-1)
    small_angles_num = small_angles_mask.sum()
    small_angles_indices = small_angles_mask.nonzero().squeeze()

    if small_angles_num == batch_size:
        # Taylor expansion
        I = I.expand(batch_size, 4, 4)
        xi_w = se3_wedge(xi)
        return I + xi_w

    xi_w = se3_wedge(xi)
    xi_w2 = xi_w.bmm(xi_w)
    xi_w3 = xi_w2.bmm(xi_w)

    phi2 = phi.pow(2)
    phi3 = phi.pow(3)

    cos_phi = torch.cos(phi)
    sin_phi = torch.sin(phi)

    I_full = I.expand(batch_size, 4, 4)
    t2 = (1 - cos_phi) / phi2
    t3 = (phi - sin_phi) / phi3
    t2 = t2.view(-1, 1, 1).expand_as(I_full)
    t3 = t3.view(-1, 1, 1).expand_as(I_full)

    T = I_full + xi_w + t2 * xi_w2 + t3 * xi_w3

    if 0 < small_angles_num < batch_size:
        I_small = I.expand(small_angles_num, 4, 4)
        if small_angles_num == 1:
            xi_w = se3_wedge(xi[small_angles_indices].view(1, 6))
        else:
            xi_w = se3_wedge(xi[small_angles_indices])
        small_exp = I + xi_w
        T[small_angles_indices] = small_exp

    return T


def se3_exp_batch(x):  # [N, 6]
    rho = x[:, :3]
    phi = x[:, 3:]
    theta = torch.norm(phi, dim=1, keepdim=True)  # [N, 1]

    R = so3_exp_batch(phi)  # [N, 3, 3]

    K = batched_skew(phi)
    theta2 = theta**2
    theta3 = theta**3

    I = torch.eye(3, device=x.device).unsqueeze(0)  # [1, 3, 3]

    a = (1 - torch.cos(theta)) / theta2
    b = (theta - torch.sin(theta)) / theta3

    a[theta < 1e-5] = 0.5
    b[theta < 1e-5] = 1 / 6

    K2 = torch.bmm(K, K)
    V = I + a[:, None] * K + b[:, None] * K2  # [N, 3, 3]

    t = torch.bmm(V, rho.unsqueeze(-1)).squeeze(-1)  # [N, 3]

    T = torch.eye(4, device=x.device).unsqueeze(0).repeat(x.shape[0], 1, 1)  # [N, 4, 4]
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T  # [N, 4, 4]


def se3_log_batch(T):  # [N, 4, 4]
    # Delegate to se3_log, which uses so3_log + so3_inv_left_jacobian
    # correctly. The previous implementation built phi from (R - R^T)/2
    # without scaling by theta/sin(theta), producing sin(theta) * axis
    # instead of theta * axis. That biased every SE(3) error by sin(.)
    # on rotation magnitude (e.g. 4.5% off at 30 deg, 17% at 60 deg).
    return se3_log(T)


def se3_error_batch(T_d, T):  # [B,N,4,4],  [B,N,4,4]
    # Compute T_e = inv(T_d) @ T for each element in the batch
    if T.dim() == 3 and T_d.dim() == 3:
        T = T.unsqueeze(0)
        T_d = T_d.unsqueeze(0)
    T_inv = torch.linalg.inv_ex(T, check_errors=True)[0]  # [B, N, 4, 4]
    T_e = torch.matmul(T_d, T_inv)  # [B, N, 4, 4]
    B, N = T_e.shape[:2]
    T_e_flat = T_e.view(B * N, 4, 4)
    log_T_e_flat = se3_log_batch(T_e_flat)  # [B*N, 6]
    log_T_e = log_T_e_flat.view(B, N, 6)
    return log_T_e


def se3_error_xyz_rpy(T_d, T):  # [B,N,4,4], [B,N,4,4]
    # Compute T_e = inv(T_d) @ T for each element in the batch
    T_d_inv = torch.linalg.inv_ex(T_d, check_errors=True)[0]  # [B, N, 4, 4]
    T_e = torch.matmul(T_d_inv, T)  # [B, N, 4, 4]

    # Extract translation error
    t_error = T_e[:, :, :3, 3]  # [B, N, 3]

    # Extract rotation matrix
    R_error = T_e[:, :, :3, :3]  # [B, N, 3, 3]

    # Flatten for conversion to RPY using scipy
    B, N = R_error.shape[:2]
    R_error_flat = R_error.contiguous().view(B * N, 3, 3).cpu().detach().numpy()
    rpy_flat = R.from_matrix(R_error_flat).as_euler("xyz", degrees=False)  # [B*N, 3]
    rpy = torch.tensor(rpy_flat, dtype=T.dtype, device=T.device).view(B, N, 3)
    rpy = rpy * 10
    # Concatenate translation and rotation errors
    error = torch.cat([t_error, rpy], dim=-1)  # [B, N, 6]
    return error


def se3_inv(T):

    if T.dim() < 3:
        T = T.unsqueeze(0)

    # Batch invert Nx4x4 SE(3) matrices
    Rt = T[:, 0:3, 0:3].transpose(1, 2)
    t = T[:, 0:3, 3:4]

    T_inv = T.clone()
    # T_inv = T.new(T.size()).zero_()
    # T_inv[:,3,3] = 1.0

    T_inv[:, 0:3, 0:3] = Rt
    T_inv[:, 0:3, 3:4] = -Rt.bmm(t)

    return T_inv


def se3_Q(rho, phi):
    # SE(3) Q function
    # Used in the SE(3) jacobians
    # See b

    ph = vec_norms(phi)

    ph_test = phi.norm(p=2, dim=1)

    ph2 = ph * ph
    ph3 = ph2 * ph
    ph4 = ph3 * ph
    ph5 = ph4 * ph

    rx = so3_wedge(rho)
    px = so3_wedge(phi)

    # Turn Nx1 into a Nx3x3 (with each 3x3 having 9 identical numbers)
    cph = torch.cos(ph).view(-1, 1, 1).expand_as(rx)
    sph = torch.sin(ph).view(-1, 1, 1).expand_as(rx)
    ph = ph.view(-1, 1, 1).expand_as(rx)
    ph2 = ph2.view(-1, 1, 1).expand_as(rx)
    ph3 = ph3.view(-1, 1, 1).expand_as(rx)
    ph4 = ph4.view(-1, 1, 1).expand_as(rx)
    ph5 = ph5.view(-1, 1, 1).expand_as(rx)

    m1 = 0.5
    m2 = (ph - sph) / ph3
    m3 = (ph2 + 2.0 * cph - 2.0) / (2.0 * ph4)
    m4 = (2.0 * ph - 3.0 * sph + ph * cph) / (2.0 * ph5)

    t1 = m1 * rx
    t2 = m2 * (px.bmm(rx) + rx.bmm(px) + px.bmm(rx).bmm(px))
    t3 = m3 * (px.bmm(px).bmm(rx) + rx.bmm(px).bmm(px) - 3.0 * px.bmm(rx).bmm(px))
    t4 = m4 * (px.bmm(rx).bmm(px).bmm(px) + px.bmm(px).bmm(rx).bmm(px))

    Q = t1 + t2 + t3 + t4

    return Q


def se3_left_jacobian(xi):
    """Computes SE(3) left jacobian of N xi vectors (arranged into NxD tensor)"""
    rho = xi[:, 0:3]
    phi = xi[:, 3:6]

    batch_size = xi.size(0)
    angles = vec_norms(xi[:, 3:6])

    # If angle is close to zero, use first-order Taylor expansion
    small_angles_mask = angles.lt(EPS).view(-1)
    small_angles_num = small_angles_mask.sum()
    small_angles_indices = small_angles_mask.nonzero().squeeze()

    if small_angles_num == batch_size:
        # Taylor expansion
        I = xi.new(6, 6).zero_()
        I[0, 0] = I[1, 1] = I[2, 2] = I[3, 3] = I[4, 4] = I[5, 5] = 1.0
        I = I.expand(batch_size, 6, 6)
        return I + 0.5 * se3_curly_wedge(xi)

    J = so3_left_jacobian(phi)
    Q = se3_Q(rho, phi)
    zero_mat = xi.new(3, 3).zero_().expand(batch_size, 3, 3)

    upper_rows = torch.cat((J, Q), 2)
    lower_rows = torch.cat((zero_mat, J), 2)

    J = torch.cat((upper_rows, lower_rows), 1)

    if 0 < small_angles_num < batch_size:
        I = xi.new(6, 6).zero_()
        I[0, 0] = I[1, 1] = I[2, 2] = I[3, 3] = I[4, 4] = I[5, 5] = 1.0
        I = I.expand(small_angles_num, 6, 6)
        small_J = I + 0.5 * se3_curly_wedge(xi[small_angles_indices])
        J[small_angles_indices] = small_J

    return J


def se3_inv_left_jacobian(xi):
    """Computes SE(3) inverse left jacobian of N xi vectors (arranged into NxD tensor)"""
    rho = xi[:, 0:3]
    phi = xi[:, 3:6]

    batch_size = xi.size(0)
    angles = vec_norms(xi[:, 3:6])

    # If angle is close to zero, use first-order Taylor expansion
    small_angles_mask = angles.lt(EPS).view(-1)
    small_angles_num = small_angles_mask.sum()
    small_angles_indices = small_angles_mask.nonzero().squeeze()

    if small_angles_num == batch_size:
        # Taylor expansion
        I = xi.new(6, 6).zero_()
        I[0, 0] = I[1, 1] = I[2, 2] = I[3, 3] = I[4, 4] = I[5, 5] = 1.0
        I = I.expand(batch_size, 6, 6)
        return I - 0.5 * se3_curly_wedge(xi)

    invl_j = so3_inv_left_jacobian(phi)
    Q = se3_Q(rho, phi)
    zero_mat = xi.new(3, 3).zero_().expand(batch_size, 3, 3)

    upper_rows = torch.cat((invl_j, -invl_j.bmm(Q).bmm(invl_j)), 2)
    lower_rows = torch.cat((zero_mat, invl_j), 2)

    inv_J = torch.cat((upper_rows, lower_rows), 1)

    if 0 < small_angles_num < batch_size:
        I = xi.new(6, 6).zero_()
        I[0, 0] = I[1, 1] = I[2, 2] = I[3, 3] = I[4, 4] = I[5, 5] = 1.0
        I = I.expand(small_angles_num, 6, 6)
        small_inv_J = I - 0.5 * se3_curly_wedge(xi[small_angles_indices])
        inv_J[small_angles_indices] = small_inv_J

    return inv_J
