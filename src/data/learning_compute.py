from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


def _split_code(split: str) -> int:
    mapping = {
        "train": 0,
        "val": 1,
        "test": 2,
    }
    if split not in mapping:
        raise ValueError(f"Unknown split: {split}")
    return mapping[split]


def _rng_for_index(seed: int, split: str, idx: int) -> np.random.Generator:
    sequence = np.random.SeedSequence([seed, _split_code(split), idx])
    return np.random.default_rng(sequence)


def _normalize_joint(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = float(min(A.min(), B.min()))
    hi = float(max(A.max(), B.max()))
    if hi - lo < 1e-12:
        return np.zeros_like(A, dtype=np.float32), np.zeros_like(B, dtype=np.float32)
    return ((A - lo) / (hi - lo)).astype(np.float32), ((B - lo) / (hi - lo)).astype(np.float32)


def generate_learning_compute_game(
    game_type: str,
    dim: int,
    rng: np.random.Generator,
    gaussian_mean_low: float = 0.0,
    gaussian_mean_high: float = 1.0,
    gaussian_std: float = 1.0,
    gaussian_normalization: str = "game",
) -> tuple[np.ndarray, np.ndarray]:
    if game_type == "uniform":
        A = rng.uniform(0.0, 1.0, size=(dim, dim)).astype(np.float32)
        B = rng.uniform(0.0, 1.0, size=(dim, dim)).astype(np.float32)
        return A, B

    if game_type == "gaussian":
        mean = rng.uniform(gaussian_mean_low, gaussian_mean_high)
        A = rng.normal(mean, gaussian_std, size=(dim, dim))
        B = rng.normal(mean, gaussian_std, size=(dim, dim))
        if gaussian_normalization == "game":
            return _normalize_joint(A, B)
        if gaussian_normalization == "none":
            return A.astype(np.float32), B.astype(np.float32)
        raise ValueError(f"Unknown Gaussian normalization: {gaussian_normalization}")

    raise ValueError(f"Unknown game type: {game_type}")


class LearningComputeDataset(Dataset):
    """Procedural datasets used by Learning to Compute Approximate NE."""

    def __init__(
        self,
        dim: int,
        num_games: int,
        game_type: str,
        seed: int = 42,
        split: str = "train",
        gaussian_mean_low: float = 0.0,
        gaussian_mean_high: float = 1.0,
        gaussian_std: float = 1.0,
        gaussian_normalization: str = "game",
    ) -> None:
        self.dim = dim
        self.num_games = num_games
        self.game_type = game_type
        self.seed = seed
        self.split = split
        self.gaussian_mean_low = gaussian_mean_low
        self.gaussian_mean_high = gaussian_mean_high
        self.gaussian_std = gaussian_std
        self.gaussian_normalization = gaussian_normalization

    def __len__(self) -> int:
        return self.num_games

    def __getitem__(self, idx: int):
        rng = _rng_for_index(self.seed, self.split, idx)
        A, B = generate_learning_compute_game(
            game_type=self.game_type,
            dim=self.dim,
            rng=rng,
            gaussian_mean_low=self.gaussian_mean_low,
            gaussian_mean_high=self.gaussian_mean_high,
            gaussian_std=self.gaussian_std,
            gaussian_normalization=self.gaussian_normalization,
        )
        x = np.concatenate([A.reshape(-1), B.reshape(-1)], axis=0).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(A), torch.from_numpy(B)
