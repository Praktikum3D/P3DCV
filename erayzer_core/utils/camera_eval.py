"""
Camera Pose Evaluation Utilities

Adapted from:
https://github.com/facebookresearch/vggt/blob/evaluation/evaluation/test_co3d.py#L163
"""
import torch
import numpy as np


def closed_form_inverse_se3(se3):
    R = se3[:, :3, :3]
    T = se3[:, :3, 3:]

    R_T = R.transpose(1, 2)
    t_new = -torch.bmm(R_T, T)

    inv = torch.eye(4, device=se3.device, dtype=se3.dtype).unsqueeze(0).repeat(se3.size(0), 1, 1)
    inv[:, :3, :3] = R_T
    inv[:, :3, 3:] = t_new

    return inv


def build_pair_index(N):
    i1_, i2_ = torch.combinations(torch.arange(N), 2, with_replacement=False).unbind(-1)
    return i1_, i2_


def rotation_angle_deg(R_gt, R_pred, eps=1e-15):
    rel_R = torch.bmm(R_gt.transpose(1, 2), R_pred)
    trace = rel_R.diagonal(offset=0, dim1=-2, dim2=-1).sum(-1)
    angle = torch.arccos(torch.clamp((trace - 1) / 2, -1 + eps, 1 - eps))
    return angle * 180.0 / np.pi


def translation_angle_deg(t_gt, t_pred, eps=1e-15):
    t_gt = t_gt / (t_gt.norm(dim=1, keepdim=True) + eps)
    t_pred = t_pred / (t_pred.norm(dim=1, keepdim=True) + eps)
    cos = torch.clamp((t_gt * t_pred).sum(dim=1), -1 + eps, 1 - eps)
    angle = torch.acos(cos)
    return torch.min(angle, np.pi - angle) * 180.0 / np.pi


def calculate_rpa(errors, thresholds):
    sorted_errs = np.sort(errors)
    rpas = {}
    for t in thresholds:
        covered = (sorted_errs <= t).sum()
        rpa = (covered / len(sorted_errs)) if len(sorted_errs) > 0 else 0.0
        rpas[f"RPA@{t}"] = rpa
    return rpas


def evaluate_camera_pose_metrics(gt_c2w, pred_c2w, thresholds=[5, 15, 30]):
    device = gt_c2w.device

    B = gt_c2w.shape[0]
    i1, i2 = build_pair_index(B)

    gt_w2c = torch.inverse(gt_c2w)
    pred_w2c = torch.inverse(pred_c2w)

    rel_gt = torch.bmm(gt_w2c[i1], closed_form_inverse_se3(gt_w2c[i2]))
    rel_pred = torch.bmm(pred_w2c[i1], closed_form_inverse_se3(pred_w2c[i2]))

    r_err = rotation_angle_deg(rel_gt[:, :3, :3], rel_pred[:, :3, :3]).cpu().numpy()
    t_err = translation_angle_deg(rel_gt[:, :3, 3], rel_pred[:, :3, 3]).cpu().numpy()

    max_err = np.maximum(r_err, t_err)

    # Compute RPAs
    rpas = calculate_rpa(max_err, thresholds=thresholds)

    return rpas

def align_similarity(source_c2w, target_c2w, eps=1e-12):
    """The similarity that carries `source_c2w` into the frame and the scale of `target_c2w`.

    Camera poses are determined only up to a similarity: rotate, translate and scale a whole
    trajectory and nothing about the pictures changes, because the scene scales with it. So ground
    truth poses and predicted poses live in different frames AND different units, and a ground
    truth pose handed to a model as it comes is in a unit the model's depths know nothing about.

    This is Umeyama's closed form fit (Umeyama 1991, the form Horn's method also gives) on the
    camera CENTRES: the rotation R, the scale c and the translation t minimising
    sum ||c R x_i + t - y_i||^2 over the centres, with the reflection case handled through the
    determinant so that R is a rotation and never a mirror.

    WRITTEN HERE, AND NEW. `evaluate_camera_pose_metrics` above does NOT determine a scale and
    there is nothing in it to reuse: it compares relative rotations and the DIRECTION of relative
    translations, normalising the translation to a unit vector, so it is scale free by
    construction. That is the right thing for a pose metric and useless for putting poses into a
    model, so this is a second procedure and is named as one rather than passed off as the same.

    `source_c2w` and `target_c2w` are [n, 4, 4] camera to world matrices. Returns the aligned
    source poses, [n, 4, 4], and the scale, so a caller can report it and notice when it is absurd.
    Fewer than two cameras, or cameras that all sit in one spot, carry no scale information at all;
    the scale is then 1.0 and the alignment is rotation and translation only.
    """
    source_centres = source_c2w[:, :3, 3]
    target_centres = target_c2w[:, :3, 3]

    source_mean = source_centres.mean(dim=0)
    target_mean = target_centres.mean(dim=0)
    source_centred = source_centres - source_mean
    target_centred = target_centres - target_mean

    variance = (source_centred**2).sum(dim=1).mean()
    covariance = (target_centred.T @ source_centred) / source_centres.shape[0]
    u, singular, vt = torch.linalg.svd(covariance.double())

    correction = torch.eye(3, dtype=torch.float64, device=u.device)
    if torch.det(u) * torch.det(vt) < 0:
        correction[2, 2] = -1.0  # a reflection is not a rotation
    rotation = (u @ correction @ vt).to(source_c2w.dtype)

    if variance <= eps or source_centres.shape[0] < 2:
        scale = torch.ones((), dtype=source_c2w.dtype, device=source_c2w.device)
    else:
        scale = (torch.diag(singular) * correction).trace().to(source_c2w.dtype) / variance
    translation = target_mean - scale * (rotation @ source_mean)

    aligned = source_c2w.clone()
    aligned[:, :3, :3] = rotation @ source_c2w[:, :3, :3]
    aligned[:, :3, 3] = scale * (source_centres @ rotation.T) + translation
    return aligned, scale
