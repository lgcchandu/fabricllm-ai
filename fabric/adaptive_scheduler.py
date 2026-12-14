"""Multi-objective adaptive fabric scheduler."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SchedulerWeights:

    latency: float = 0.55

    backlog: float = 0.20

    pressure: float = 0.15

    deadline: float = 0.10

    def __post_init__(self):

        values = (
            self.latency,
            self.backlog,
            self.pressure,
            self.deadline,
        )

        if any(
            not math.isfinite(value)
            or value < 0
            for value in values
        ):

            raise ValueError(
                "Invalid scheduling weights"
            )

        if sum(values) <= 0:

            raise ValueError(
                "At least one weight "
                "must be positive"
            )

    @property
    def total(self):

        return (
            self.latency
            + self.backlog
            + self.pressure
            + self.deadline
        )


class AdaptiveScheduler:

    def __init__(
        self,
        weights=None,
    ):

        self.weights = (
            weights
            or SchedulerWeights()
        )

        self.decisions = 0

        self.last_scores = {}

    def score(
        self,
        request,
        estimate,
    ):

        deadline = max(
            request.deadline_us,
            1e-12,
        )

        latency_cost = (
            estimate.response_us
            / deadline
        )

        backlog_cost = (
            estimate.backlog_us
            / deadline
        )

        pressure_cost = (
            estimate.pressure
        )

        deadline_cost = (
            estimate.deadline_penalty
            * request.priority
        )

        weights = self.weights

        return (
            weights.latency
            * latency_cost

            + weights.backlog
            * backlog_cost

            + weights.pressure
            * pressure_cost

            + weights.deadline
            * deadline_cost

        ) / weights.total

    def select(
        self,
        request,
        estimates,
    ):

        if not estimates:

            raise ValueError(
                "No feasible execution paths"
            )

        self.last_scores = {
            estimate.path: self.score(
                request,
                estimate,
            )
            for estimate in estimates
        }

        selected = min(
            estimates,
            key=lambda item: (
                self.last_scores[item.path],
                item.response_us,
                item.path,
            ),
        )

        self.decisions += 1

        return selected.path


def ablation_weights():

    """Predefined cost-component ablations."""

    return {

        "latency_only": SchedulerWeights(
            latency=1.0,
            backlog=0.0,
            pressure=0.0,
            deadline=0.0,
        ),

        "without_backlog": SchedulerWeights(
            latency=0.55,
            backlog=0.0,
            pressure=0.15,
            deadline=0.10,
        ),

        "without_pressure": SchedulerWeights(
            latency=0.55,
            backlog=0.20,
            pressure=0.0,
            deadline=0.10,
        ),

        "without_deadline": SchedulerWeights(
            latency=0.55,
            backlog=0.20,
            pressure=0.15,
            deadline=0.0,
        ),

        "complete": SchedulerWeights(),
    }
