"""MILK Transcribe global-memory EEND-VC experimental model.

Torch-heavy modules are deliberately not imported at package initialization so corpus
validation and label generation stay runnable in a minimal standard-library environment.
"""

__all__ = [
    "ActiveSubsetSpace",
    "FullSpeakerResegmenter",
    "GlobalMemoryEENDVC",
    "GlobalSpeakerMemory",
    "LocalPowersetEEND",
]


def __getattr__(name: str):
    if name == "ActiveSubsetSpace":
        from .powerset import ActiveSubsetSpace

        return ActiveSubsetSpace
    if name in {
        "FullSpeakerResegmenter",
        "GlobalMemoryEENDVC",
        "GlobalSpeakerMemory",
        "LocalPowersetEEND",
    }:
        from . import architecture

        return getattr(architecture, name)
    raise AttributeError(name)
