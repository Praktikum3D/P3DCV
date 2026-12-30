"""Put poses into the frame and scale of other poses, without changing the relative geometry."""

import torch


def match_gauge(c2w: torch.Tensor, reference: torch.Tensor, view: int) -> torch.Tensor:
    """c2w, reference [S, V, 4, 4]. One similarity per scene: pose `view` lands exactly on the
    reference pose, and the median distance of the other centres to it becomes that of the reference.

    A refinement from matches cannot fix the global frame and scale, but the network that builds the
    scene expects them where its own pose head puts them (the canonical view at the identity)."""
    R, t = c2w[..., :3, :3], c2w[..., :3, 3]
    R_ref, t_ref = reference[..., :3, :3], reference[..., :3, 3]
    others = [i for i in range(c2w.shape[1]) if i != view]
    size = lambda x: (x[:, others] - x[:, view : view + 1]).norm(dim=-1).median(dim=1).values.clamp_min(1e-8)
    turn = R_ref[:, view] @ R[:, view].transpose(-1, -2)
    out = c2w.clone()
    out[..., :3, :3] = turn[:, None] @ R
    shift = (turn[:, None] @ (t - t[:, view : view + 1])[..., None])[..., 0]
    out[..., :3, 3] = shift * (size(t_ref) / size(t))[:, None, None] + t_ref[:, view : view + 1]
    return out
