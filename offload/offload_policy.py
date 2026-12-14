"""Infrastructure offloading policy definitions."""

from dataclasses import dataclass
from enum import Enum

from offload.host_model import (
    validate_integer,
    validate_nonnegative,
)


class OffloadPolicy(str, Enum):
    HOST_ONLY = "host_only"
    FULL_OFFLOAD = "full_offload"
    BATCHED_OFFLOAD = "batched_offload"
    ADAPTIVE_OFFLOAD = "adaptive_offload"


@dataclass(frozen=True)
class PolicySpec:
    """Configuration for infrastructure execution policies."""

    policy: OffloadPolicy = OffloadPolicy.HOST_ONLY

    batch_size: int = 1

    batch_timeout_us: float = 25.0

    adaptive_margin_us: float = 0.0

    def __post_init__(self) -> None:

        object.__setattr__(
            self,
            "policy",
            OffloadPolicy(self.policy),
        )

        validate_integer(
            "batch_size",
            self.batch_size,
        )

        validate_nonnegative(
            "batch_timeout_us",
            self.batch_timeout_us,
        )

        validate_nonnegative(
            "adaptive_margin_us",
            self.adaptive_margin_us,
        )

    @property
    def effective_batch_size(self) -> int:

        if self.policy == OffloadPolicy.BATCHED_OFFLOAD:
            return self.batch_size

        return 1

    def snapshot(self) -> dict:

        return {
            "policy": self.policy.value,
            "batch_size": self.batch_size,
            "effective_batch_size": (
                self.effective_batch_size
            ),
            "batch_timeout_us": self.batch_timeout_us,
            "adaptive_margin_us": (
                self.adaptive_margin_us
            ),
        }


@dataclass(frozen=True)
class PolicyDecision:
    """Execution decision for one infrastructure request."""

    offload: bool

    reason: str

    estimated_host_completion_us: float

    estimated_offload_completion_us: float

    def snapshot(self) -> dict:

        return {
            "offload": self.offload,
            "reason": self.reason,
            "estimated_host_completion_us": (
                self.estimated_host_completion_us
            ),
            "estimated_offload_completion_us": (
                self.estimated_offload_completion_us
            ),
        }


def choose_execution(
    spec: PolicySpec,
    estimated_host_completion_us: float,
    estimated_offload_completion_us: float,
) -> PolicyDecision:
    """Select an execution path.

    Adaptive decisions use current resource reservations.

    They do not assume knowledge of future arrivals.
    """

    validate_nonnegative(
        "estimated_host_completion_us",
        estimated_host_completion_us,
    )

    validate_nonnegative(
        "estimated_offload_completion_us",
        estimated_offload_completion_us,
    )

    if spec.policy == OffloadPolicy.HOST_ONLY:

        offload = False

        reason = "host_only_policy"

    elif spec.policy == OffloadPolicy.FULL_OFFLOAD:

        offload = True

        reason = "full_offload_policy"

    elif spec.policy == OffloadPolicy.BATCHED_OFFLOAD:

        offload = True

        reason = "batched_offload_policy"

    elif spec.policy == OffloadPolicy.ADAPTIVE_OFFLOAD:

        offload = (
            estimated_offload_completion_us
            + spec.adaptive_margin_us
            < estimated_host_completion_us
        )

        reason = (
            "estimated_offload_advantage"
            if offload
            else "estimated_host_advantage"
        )

    else:

        raise ValueError(
            f"Unsupported policy: {spec.policy}"
        )

    return PolicyDecision(
        offload=offload,
        reason=reason,
        estimated_host_completion_us=(
            estimated_host_completion_us
        ),
        estimated_offload_completion_us=(
            estimated_offload_completion_us
        ),
    )
