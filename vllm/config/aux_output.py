# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for execution auxiliary outputs."""

from typing import Any, Self

from pydantic import Field, model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors


@config
class AuxOutputConfig:
    """Configuration for auxiliary-output delivery."""

    enable_return_routed_experts: bool = False
    """Capture and return routed-experts auxiliary outputs."""

    activation_capture_dir: str | None = Field(default=None, min_length=1)
    """Root for per-run, native-precision residual-stream archives."""

    activation_buffer_bytes: int = Field(default=64 << 20, gt=0)
    """Maximum pinned activation staging bytes. Device staging uses the same size."""

    max_bytes: int | None = Field(default=None, gt=0)
    """Initial capacity, or `None` to derive it from the KV cache capacity.
    Grows when every object is referenced."""

    object_key_prefix: str | None = None
    """Deliver every request's auxiliary outputs as shared objects under this
    key prefix, listed in `aux_objects`, instead of inline; a new one per
    engine start."""

    object_store: str = "mooncake"
    """Store of those objects: `"mooncake"`, or the qualified name of an
    `AuxObjectStore` class."""

    object_store_extra_config: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments of the object store's `create`, e.g.
    `MooncakeAuxObjectStore.create`."""

    @model_validator(mode="after")
    def _check_object_key_prefix(self) -> Self:
        prefix = self.object_key_prefix
        if prefix is not None and not (prefix and "/" not in prefix):
            raise ValueError("object_key_prefix must be non-empty and without '/'.")
        return self

    @property
    def enabled(self) -> bool:
        """Whether the routed-experts delivery path is enabled."""
        return self.enable_return_routed_experts

    def compile_factors(self) -> CompileFactors:
        """WARNING: Whenever a new field is added to this config, add it to
        `ignored_factors` if it does not affect the computation graph.
        """
        ignored_factors = {
            "max_bytes",
            "activation_capture_dir",
            "activation_buffer_bytes",
            "object_key_prefix",
            "object_store",
            "object_store_extra_config",
        }
        factors = get_compile_factors(self, ignored_factors)
        if self.activation_capture_dir is not None:
            factors["capture_residuals"] = True
        return factors
