from dataclasses import dataclass
from pathlib import Path

# Automatically find the project root (NAR-GT/)
ROOT_DIR = Path(__file__).parent.parent.resolve()

@dataclass
class CONFIG:
    DIM: int = 3
    NR_SAMPLES: int = 10000
    IS_PURE: bool = False

    # Training
    SEED: int = 42
    EPOCHS: int = 80
    BATCH_SIZE: int = 32
    HEADS: int = 4
    HIDDEN_CHANNELS: int = 32
    LEARNING_RATE: float = 0.002
    DROPOUT: float = 0.1

    @property
    def DATA_DIR(self) -> Path:
        return ROOT_DIR / "data"

    @property
    def MODEL_DIR(self) -> Path:
        return ROOT_DIR / "trained_models"





