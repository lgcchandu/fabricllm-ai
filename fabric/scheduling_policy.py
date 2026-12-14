"""Baseline scheduling policies for E10."""

from dataclasses import dataclass
from enum import Enum


PATHS = (
    "host",
    "offload_a",
    "offload_b",
)


class SchedulingPolicy(str, Enum):

    STATIC_HOST = "static_host"

    STATIC_OFFLOAD = "static_offload"

    ROUND_ROBIN = "round_robin"

    LEAST_LOADED = "least_loaded"

    EARLIEST_COMPLETION = (
        "earliest_completion"
    )

    ADAPTIVE = "adaptive"


@dataclass(frozen=True)
class PathEstimate:

    path: str

    response_us: float

    backlog_us: float

    pressure: float

    host_service_us: float

    deadline_penalty: float


class BaselineScheduler:

    def __init__(
        self,
        policy,
    ):

        self.policy = SchedulingPolicy(
            policy
        )

        self.decisions = 0

    def select(
        self,
        request,
        estimates,
    ):

        if not estimates:

            raise ValueError(
                "No available execution paths"
            )

        paths = {
            item.path: item
            for item in estimates
        }

        if self.policy == (
            SchedulingPolicy.STATIC_HOST
        ):

            selected = "host"

        elif self.policy == (
            SchedulingPolicy.STATIC_OFFLOAD
        ):

            selected = "offload_a"

        elif self.policy == (
            SchedulingPolicy.ROUND_ROBIN
        ):

            available = [
                path
                for path in PATHS
                if path in paths
            ]

            selected = available[
                self.decisions
                % len(available)
            ]

        elif self.policy == (
            SchedulingPolicy.LEAST_LOADED
        ):

            selected = min(
                estimates,
                key=lambda item: (
                    item.backlog_us,
                    item.response_us,
                    item.path,
                ),
            ).path

        elif self.policy == (
            SchedulingPolicy.EARLIEST_COMPLETION
        ):

            selected = min(
                estimates,
                key=lambda item: (
                    item.response_us,
                    item.path,
                ),
            ).path

        else:

            raise ValueError(
                "Use AdaptiveScheduler "
                "for adaptive scheduling"
            )

        if selected not in paths:

            raise ValueError(
                "Selected path unavailable"
            )

        self.decisions += 1

        return selected
