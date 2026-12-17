"""Snapshot and restore the T3 backbone's attention hooks and config.

Upstream `AlignmentStreamAnalyzer` installs forward hooks on the backbone's
attention layers and switches the backbone to eager attention with
`output_attentions=True`. Nothing removes them, so a long-lived server would
accumulate hooks and pay for full attention matrices on every later forward.
The transformers output-capturing hooks installed on the first forward belong
to the same lifetime: they are removed with the rest and the model's
"already hooked" marker is reset so the next decode installs them afresh.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

_MISSING = object()


@contextmanager
def restore_attention_state(tfmr: torch.nn.Module) -> Iterator[None]:
    """Restore `tfmr`'s forward hooks and attention config on every exit."""
    modules = list(tfmr.modules())
    hooks_before = {id(module): dict(module._forward_hooks) for module in modules}
    capturing_before: dict[int, Any] = {
        id(module): module.__dict__.get("_output_capturing_hooks_installed", _MISSING)
        for module in modules
    }
    config = getattr(tfmr, "config", None)
    output_attentions = getattr(config, "output_attentions", False)
    attn_implementation = getattr(config, "_attn_implementation", None)
    try:
        yield
    finally:
        for module in modules:
            module._forward_hooks.clear()
            module._forward_hooks.update(hooks_before[id(module)])
            marker = capturing_before[id(module)]
            if marker is _MISSING:
                module.__dict__.pop("_output_capturing_hooks_installed", None)
            else:
                module.__dict__["_output_capturing_hooks_installed"] = marker
        if config is not None:
            config.output_attentions = output_attentions
            if attn_implementation is not None:
                config._attn_implementation = attn_implementation
