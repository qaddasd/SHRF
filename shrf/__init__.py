"""SHRF: Shrinkage Heap Regression Forest — attention-free memory."""
from importlib import import_module

from .config import SHRFConfig
from .delta import SHRFDeltaConfig, SHRFDeltaLayer, SHRFDeltaState

__all__ = [
    "AttentionConfig",
    "AttentionLayer",
    "AttentionState",
    "EpisodicTier",
    "IDTape",
    "LocalConfig",
    "LocalLayer",
    "LocalState",
    "RecurrentCache",
    "SHRFConfig",
    "SHRFDecoder",
    "SHRFDeltaConfig",
    "SHRFDeltaLayer",
    "SHRFDeltaState",
    "SHRFForCausalLM",
    "SHRFUniversalConfig",
    "SHRFLayer",
    "UniversalTokenizer",
    "chunked_cross_entropy",
    "shrf_from_hf_config",
    "transplant_hf_weights",
]
_MODULE = {
    "AttentionConfig": "attention",
    "AttentionLayer": "attention",
    "AttentionState": "attention",
    "LocalConfig": "attention",
    "LocalLayer": "attention",
    "LocalState": "attention",
    "SHRFLayer": "layer",
    "SHRFDecoder": "decoder",
    "chunked_cross_entropy": "decoder",
    "RecurrentCache": "cache",
    "IDTape": "tape",
    "EpisodicTier": "episodic",
    "SHRFForCausalLM": "hf",
    "SHRFUniversalConfig": "hf",
    "UniversalTokenizer": "tokenizer",
    "shrf_from_hf_config": "convert",
    "transplant_hf_weights": "convert",
}


def __getattr__(name):
    if name not in _MODULE:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULE[name]}", __name__), name)
    globals()[name] = value
    return value
