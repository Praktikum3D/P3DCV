import torch

from train import ema_model_state, update_ema


def test_ema_follows_weights_and_keeps_dtype():
    model = torch.nn.Linear(3, 2)
    ema = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    start = ema["weight"].clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    for n in range(200):
        update_ema(model, ema, 0.9, n)
    # after many updates towards a fixed target the average sits at the target
    assert torch.allclose(ema["weight"], start + 1.0, atol=1e-4)
    state = ema_model_state(model, ema)
    assert set(state) == set(model.state_dict())
    assert all(state[k].dtype == v.dtype for k, v in model.state_dict().items())


def test_ema_warm_start_moves_fast_at_first():
    model = torch.nn.Linear(2, 2)
    ema = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    start = ema["weight"].clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    update_ema(model, ema, 0.999, 0)
    # the first update uses decay 0.1, not 0.999
    assert torch.allclose(ema["weight"], start + 0.9, atol=1e-5)
