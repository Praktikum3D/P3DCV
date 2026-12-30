import torch

from training.pose_gauge import match_gauge
from training.sampson_refine import rotation_exp


def test_similarity_is_undone():
    torch.manual_seed(0)
    a = torch.eye(4, dtype=torch.float64).repeat(3, 6, 1, 1)
    a[..., :3, :3] = rotation_exp(torch.randn(3, 6, 3, dtype=torch.float64))
    a[..., :3, 3] = torch.randn(3, 6, 3, dtype=torch.float64)
    Q = rotation_exp(torch.randn(3, 1, 3, dtype=torch.float64))
    b = a.clone()
    b[..., :3, :3] = Q @ a[..., :3, :3]
    b[..., :3, 3] = 2.5 * (Q @ a[..., :3, 3:])[..., 0] + torch.randn(3, 1, 3, dtype=torch.float64)
    assert torch.allclose(match_gauge(b, a, 3), a, atol=1e-9)
