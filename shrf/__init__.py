"""SHRF: Shrinkage Heap Regression Forest — attention-free memory."""
from importlib import import_module

from .config import SHRFConfig
from .delta import SHRFDeltaConfig, SHRFDeltaLayer, SHRFDeltaState

__all__ = [
    "AttentionConfig",
    "AttentionLayer",
    "AttentionState",
    "EpisodicBridge",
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
    "ToolRegistry",
    "UniversalInputAdapter",
    "UniversalModalityConfig",
    "UniversalTokenizer",
    "chunked_cross_entropy",
    "chunked_kl_divergence",
    "distill_cross_architecture",
    "export_gguf",
    "export_onnx",
    "export_torchscript",
    "fast_mode",
    "generate_with_tools",
    "load_safetensors_file",
    "read_gguf",
    "save_safetensors_file",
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
    "EpisodicBridge": "decoder",
    "chunked_cross_entropy": "decoder",
    "chunked_kl_divergence": "decoder",
    "distill_cross_architecture": "distill",
    "export_gguf": "export",
    "export_onnx": "export",
    "export_torchscript": "export",
    "read_gguf": "export",
    "RecurrentCache": "cache",
    "IDTape": "tape",
    "EpisodicTier": "episodic",
    "SHRFForCausalLM": "hf",
    "SHRFUniversalConfig": "hf",
    "load_safetensors_file": "hf",
    "save_safetensors_file": "hf",
    "UniversalTokenizer": "tokenizer",
    "shrf_from_hf_config": "convert",
    "transplant_hf_weights": "convert",
    "fast_mode": "_stream",
    "ToolRegistry": "tools",
    "generate_with_tools": "tools",
    "UniversalInputAdapter": "multimodal",
    "UniversalModalityConfig": "multimodal",
}


def __getattr__(name):
    if name not in _MODULE:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULE[name]}", __name__), name)
    globals()[name] = value
    return value
