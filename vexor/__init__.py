"""VEXOR: a ~62M-parameter Llama-style decoder-only language model."""

from vexor.config import VexorConfig
from vexor.model import Vexor

__all__ = ["VexorConfig", "Vexor"]
