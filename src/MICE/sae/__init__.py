"""Sparse Autoencoder (SAE) pretraining and integration package for MICE."""

from MICE.sae.config import SAERecipeConfig
from MICE.sae.data import (
    MICEPretrainedTokenExtractor,
    TokenBatches,
    TokenCache,
    stream_document_texts,
)
from MICE.sae.init_task import InitMiceWithSAE
from MICE.sae.model import TopKSAE
from MICE.sae.tasks import PrepareSAETokens, SAETokenCache, TrainSAE

__all__ = [
    "SAERecipeConfig",
    "TopKSAE",
    "MICEPretrainedTokenExtractor",
    "TokenCache",
    "TokenBatches",
    "stream_document_texts",
    "SAETokenCache",
    "PrepareSAETokens",
    "TrainSAE",
    "InitMiceWithSAE",
]
