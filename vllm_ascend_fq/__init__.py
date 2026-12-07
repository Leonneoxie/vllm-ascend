"""Fake-quant overlay plugin for vllm-ascend (entry point: ``vllm.general_plugins``)."""

from .plugin import OVERLAY_METHOD, register_plugin

__all__ = ["OVERLAY_METHOD", "register_plugin"]
