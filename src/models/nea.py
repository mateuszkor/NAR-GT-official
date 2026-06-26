from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class NashApproximator(nn.Module):
    """Paper-style fixed-size MLP for N-player equilibrium approximation.

    Input dimension is `num_players * dim ** num_players` — the flattened
    [N, T, T, ..., T] payoff tensor with N copies of T (one axis per player).
    Output is `num_players * dim` logits, decoded into N per-player strategy
    distributions of shape [N, T] via per-player softmax.

    With `num_players=2`, `in_features = 2 * dim * dim` and
    `out_features = 2 * dim` for [B, 2, T, T] payoffs."""

    def __init__(
        self,
        dim: int,
        hidden_channels: int = 1024,
        num_layers: int = 4,
        use_batchnorm: bool = True,
        affine_batchnorm: bool = False,
        init_positive: bool = True,
        num_players: int = 2,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_players = num_players
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.use_batchnorm = use_batchnorm
        self.affine_batchnorm = affine_batchnorm
        self.init_positive = init_positive

        layers = []
        in_features = num_players * (dim ** num_players)
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_channels))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_channels, affine=affine_batchnorm))
            layers.append(nn.ReLU())
            in_features = hidden_channels
        layers.append(nn.Linear(in_features, num_players * dim))
        self.net = nn.Sequential(*layers)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if not self.init_positive:
            return
        for module in self.modules():
            if isinstance(module, nn.Linear):
                scale = (1.0 / max(module.in_features, 1)) ** 0.5
                nn.init.uniform_(module.weight, 0.0, scale)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def clamp_parameters_(model: nn.Module, lo: float = 0.0, hi: float = 1.0) -> None:
    with torch.no_grad():
        for param in model.parameters():
            param.clamp_(lo, hi)


def logits_to_strategies(logits: torch.Tensor, dim: int,
                          num_players: int = 2) -> tuple[torch.Tensor, ...]:
    """Decode flat per-player logits into a tuple of N strategy distributions.

    Default `num_players=2` returns `(p1, p2)`. For N>2 returns a tuple of
    length N: `(s_1, ..., s_N)` each of shape [B, T].
    """
    grouped = logits.view(-1, num_players, dim)
    probs = F.softmax(grouped, dim=-1)
    return tuple(probs[:, p, :] for p in range(num_players))


def _nash_gap_nplayer(marginals: Sequence[torch.Tensor],
                      payoffs: Sequence[torch.Tensor]
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """N-player NashConv via einsum over joint-action axes.

    marginals: sequence of N tensors, each [B, T] mixed strategy for player p.
    payoffs:   sequence of N tensors, each [B, T, T, ..., T] payoff to player p
               (N copies of T after the batch axis).

    Returns (nash_apr, exploitability, per_player_gains):
      nash_apr        : [B] = max_p (BR_p_utility - u_p), clamped >= 0
      exploitability  : [B] = sum_p (BR_p_utility - u_p)
      per_player_gains: [B, N] stacked clamped deviation gains

    Convention matches the 2P `nash_approx_from_strategies` exactly when N=2.
    """
    N = len(marginals)
    assert len(payoffs) == N, f"Mismatched lengths: {N} marginals vs {len(payoffs)} payoffs"
    axis_names = [chr(ord('i') + q) for q in range(N)]
    payoff_subscript = 'b' + ''.join(axis_names)
    marginal_subscripts = ','.join('b' + a for a in axis_names)

    gains = []
    for p in range(N):
        # u_p = sum over joint actions of (prod_q marginal[q]) * payoff[p]
        u_p = torch.einsum(
            f'{payoff_subscript},{marginal_subscripts}->b',
            payoffs[p], *marginals,
        )
        # BR_p: marginalise out the other N-1 players' actions, take max over p's axis.
        other_marginals = [marginals[q] for q in range(N) if q != p]
        other_subscripts = ','.join('b' + axis_names[q] for q in range(N) if q != p)
        out_subscript = 'b' + axis_names[p]
        if other_marginals:
            br_per_action = torch.einsum(
                f'{payoff_subscript},{other_subscripts}->{out_subscript}',
                payoffs[p], *other_marginals,
            )
        else:
            br_per_action = payoffs[p]
        br_p = br_per_action.amax(dim=-1)
        gains.append((br_p - u_p).clamp_min(0.0))

    gains_stacked = torch.stack(gains, dim=-1)  # [B, N]
    nash_apr = torch.amax(gains_stacked, dim=-1)
    exploitability = gains_stacked.sum(dim=-1)
    return nash_apr, exploitability, gains_stacked


def nash_approx_from_strategies(
    p1: torch.Tensor,
    p2: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-player NashConv. Preserved verbatim for backward compatibility.

    For N-player use `_nash_gap_nplayer(marginals, payoffs)` directly.
    """
    u1 = torch.einsum("bi,bij,bj->b", p1, A, p2)
    br1 = torch.einsum("bij,bj->bi", A, p2).amax(dim=-1)
    gain1 = (br1 - u1).clamp_min(0.0)

    u2 = torch.einsum("bi,bij,bj->b", p1, B, p2)
    br2 = torch.einsum("bi,bij->bj", p1, B).amax(dim=-1)
    gain2 = (br2 - u2).clamp_min(0.0)

    nash_apr = torch.maximum(gain1, gain2)
    exploitability = gain1 + gain2
    return nash_apr, exploitability, torch.stack([gain1, gain2], dim=-1)


def nash_approx_loss(
    logits: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    dim: int,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    p1, p2 = logits_to_strategies(logits, dim)
    nash_apr, exploitability, gains = nash_approx_from_strategies(p1, p2, A, B)

    if reduction == "mean":
        loss = nash_apr.mean()
    elif reduction == "sum":
        loss = nash_apr.sum()
    elif reduction == "none":
        loss = nash_apr
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    metrics = {
        "nash_approx": nash_apr,
        "exploitability": exploitability,
        "gain_p1": gains[:, 0],
        "gain_p2": gains[:, 1],
        "p1": p1,
        "p2": p2,
    }
    return loss, metrics


def random_strategy_profile(batch_size: int, dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = torch.ones(batch_size, dim, device=device)
    p1 = torch.distributions.Dirichlet(alpha).sample()
    p2 = torch.distributions.Dirichlet(alpha).sample()
    return p1, p2
