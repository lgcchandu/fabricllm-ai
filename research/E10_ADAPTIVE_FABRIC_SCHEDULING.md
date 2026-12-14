# E10 - Adaptive Fabric Scheduling

## 1. Experiment Identification

- Project: FabricLLM AI
- Experiment: E10
- Development stage: 15
- Evidence type: Reservation-based simulation
- Status: Implementation pending experimental validation

## 2. Research Motivation

E09 investigated infrastructure processor offloading
and identified substantial differences between host
CPU service savings and system-level performance.

Unconditional offloading can introduce DMA
contention, additional device processing and
unfavorable end-to-end latency.

E10 investigates resource-aware execution path
selection across heterogeneous fabric resources.

## 3. Research Objective

Evaluate whether a multi-objective adaptive
scheduler can improve response latency, throughput
and deadline attainment compared with simpler
scheduling strategies.

The proposed scheduler is not assumed to be
superior before experimental evaluation.

## 4. Research Questions

RQ1: How does adaptive scheduling compare with
static execution?

RQ2: Can resource-aware scheduling reduce
unfavorable DMA contention?

RQ3: How does adaptive scheduling affect P95
and P99 response latency?

RQ4: How does scheduling respond to bursty
and phase-changing workloads?

RQ5: How does resource degradation affect
execution path selection?

RQ6: Does deadline awareness improve deadline
attainment and goodput?

RQ7: What is the measured Python scheduling
decision overhead?

RQ8: Which scheduling cost components provide
measurable benefits?

## 5. System Architecture

The modeled fabric contains:

- A shared host CPU resource pool.
- DMA engine pool A.
- DMA engine pool B.
- Infrastructure processor pool A.
- Infrastructure processor pool B.
- A shared network resource.

Three execution paths are available.

Host path:

    Host processing -> Network

Offload path A:

    Host submission -> DMA A -> IPU A
    -> Network -> Host completion

Offload path B:

    Host submission -> DMA B -> IPU B
    -> Network -> Host completion

The implementation reuses E09 service models.

## 6. Simulation Semantics

E10 uses advance resource reservations.

Requests are processed in arrival order.

Each request reserves the resources associated
with its selected execution path.

Resource reservations are non-preemptive.

A resource server cannot execute overlapping
operations.

This is not a stage-ready FIFO discrete-event
simulation.

Advance reservations may create artificial
waiting when a later-arriving request could
otherwise use an idle interval.

Consequently, E10 and E09 latency results
must not be treated as directly interchangeable.

## 7. Resource Models

The implementation reuses existing E09 models
for host processing, DMA transfers, IPU
processing and network transfer costs.

E10 does not independently recalibrate these
coefficients against physical hardware.

The network propagation component is included
in the network reservation.

E10 does not add the separate E09 IPU batch
setup stage.

These differences are retained consistently
across all E10 scheduling policies.

## 8. Scheduling Policies

S01: Static host.

Always selects host execution.

S02: Static offload.

Always selects offload path A.

S03: Round robin.

Rotates between the three available paths.

S04: Least loaded.

Selects the path with the smallest aggregate
resource backlog estimate.

S05: Earliest completion.

Selects the path with the smallest predicted
response latency.

S06: Adaptive fabric.

Selects the path with the smallest weighted
multi-objective scheduling cost.

## 9. Adaptive Scheduling Cost

The cost function combines:

- Predicted response latency.
- Estimated resource backlog.
- Resource reservation pressure.
- Predicted deadline violation penalty.

Latency and backlog are normalized by the
request's relative deadline.

The default weights are:

| Component | Weight |
|---|---:|
| Latency | 0.55 |
| Backlog | 0.20 |
| Pressure | 0.15 |
| Deadline | 0.10 |

The weights are illustrative design choices.

They are not learned or optimized from
experimental test outcomes.

## 10. Deadline Model

Requests receive priority levels from one
to three.

| Priority | Relative deadline |
|---|---:|
| 1 | 50000 microseconds |
| 2 | 20000 microseconds |
| 3 | 5000 microseconds |

A request meets its deadline when its
response latency does not exceed its
relative deadline.

These deadlines are illustrative service
objectives rather than production SLOs.

Priority affects the deadline penalty but
does not enable queue preemption.

## 11. Resource Conditions

Stable:

DMA A operates at its nominal bandwidth.

Degraded:

DMA A operates at 25 percent of its nominal
bandwidth.

Recovering:

DMA A operates at nominal bandwidth during
the first third of the workload arrival span.

Bandwidth is reduced during the middle third
and restored during the final third.

The environment derives transition boundaries
from the generated trace.

Scheduling decisions use the resource condition
sampled at the current request arrival.

Active transfers are not interrupted or
resized when bandwidth changes.

## 12. Workload Model

The workload generator uses seeded random
number generators for arrivals, payloads
and priorities.

Supported distributions:

- Uniform.
- Mixed.
- Bursty.
- Phase-changing.

Payload sizes range from 4 KiB to 64 MiB
before precision scaling.

FP16 payloads are modeled as half the size
of corresponding FP32 payloads.

No model accuracy or numerical precision
effects are evaluated.

## 13. Offered Load

The arrival rate is normalized using a fixed
FP32 host reference service demand.

Reference host core count scales the target
arrival rate.

The offered-load parameter is therefore
relative to this host reference.

It does not represent the exact utilization
of every fabric resource.

## 14. Matched Workloads

All policies in a configuration receive
identical request traces.

Matched fields include:

- Request identifier.
- Arrival timestamp.
- Payload size.
- Priority.
- Relative deadline.
- Tenant identifier.

Canonical SHA-256 trace fingerprints are
recorded for reproducibility.

Workload traces are reused across applicable
resource configurations.

## 15. Experimental Matrix

The pilot uses:

- One host core configuration.
- One DMA A bandwidth.
- One network bandwidth.
- Two precision modes.
- Two offered-load levels.
- Two workload distributions.
- Two resource conditions.
- One random seed.
- Forty requests per execution.

The full matrix uses:

- Four host core configurations.
- Four DMA A bandwidths.
- Three network bandwidths.
- Two precision modes.
- Four offered-load levels.
- Four workload distributions.
- Three resource conditions.
- Five random seeds.
- Two hundred requests per execution.

## 16. Ablation Study

Four additional adaptive variants are evaluated:

- Latency only.
- Without backlog.
- Without pressure.
- Without deadline penalty.

The complete adaptive scheduler is the
matched ablation reference.

Ablations are evaluated on a selected
subset of the primary design matrix.

Latency-only scheduling should closely
correspond to earliest-completion scheduling.

## 17. Performance Metrics

The experiment records:

- Mean response latency.
- Median response latency.
- P95 response latency.
- P99 response latency.
- Maximum response latency.
- Mean queueing time.
- Host CPU service demand.
- Request throughput.
- Deadline attainment.
- Deadline goodput.
- Execution path distribution.
- Resource utilization.
- Tenant-level latency.
- Priority-level latency.
- Measured scheduler decision overhead.

## 18. Baseline Comparisons

Static host is the primary baseline.

Earliest completion is the stronger
algorithmic reference.

The adaptive scheduler must be compared
against both.

Relative improvements are undefined when
the baseline metric is zero.

Deadline attainment differences are
reported in percentage points.

## 19. Statistical Analysis

The analysis reports arithmetic means of
per-execution percentage changes.

It also reports:

- Sample standard deviation.
- Minimum and maximum.
- Improvement counts.
- Regression counts.
- Tie counts.
- Undefined comparison counts.

These are descriptive statistics.

No significance tests or confidence
intervals are claimed.

## 20. Scheduler Overhead

Python decision overhead is measured
using perf_counter_ns.

The measurement includes path estimation
and policy selection.

All policies currently perform path
estimation, including static policies.

The resulting overhead is not included
in simulated request completion times.

The measurement is not representative
of optimized native scheduling code.

## 21. Tenant and Priority Analysis

Tenant identifiers are assigned cyclically.

Tenant-level and priority-level statistics
are recorded for descriptive analysis.

The implementation does not provide
tenant isolation, admission control or
formal fairness guarantees.

## 22. Verification

The verification pipeline checks:

- Configuration fingerprints.
- Workload fingerprints.
- Exact factorial coverage.
- Policy inventory.
- Matched workload identifiers.
- Request counts.
- Resource operation dependencies.
- Non-overlapping resource reservations.
- Host service accounting.
- Queueing accounting.
- Response latency distributions.
- Throughput and deadline metrics.
- Resource utilization.
- Relative comparison metrics.
- Selected CSV statistics.
- Figure inventory.
- SHA-256 artifact fingerprints.

The verifier does not independently
replay every adaptive scheduling decision.

It does not independently recompute
every E09 service-cost formula.

## 23. Planned Experimental Inventory

| Component | Pilot | Full |
|---|---:|---:|
| Primary configurations | 16 | 23040 |
| Primary executions | 96 | 138240 |
| Ablation configurations | 1 | 320 |
| Ablation executions | 4 | 1280 |
| Total executions | 100 | 139520 |
| Request instances | 4000 | 27904000 |
| Figure files | 18 | 18 |

These are planned counts rather than
completed experimental results.

## 24. Reproduction

Pilot:

    python -m experiments.run_e10 --mode pilot --output-dir results/e10

    python -m experiments.analyze_e10 --output-dir results/e10

    python -m experiments.verify_e10 --output-dir results/e10

Full:

    python -m experiments.run_e10 --mode full --output-dir results/e10-full

    python -m experiments.analyze_e10 --output-dir results/e10-full

    python -m experiments.verify_e10 --output-dir results/e10-full

GitHub Actions:

    .github/workflows/research-fabric.yml

## 25. Threats to Validity

The experiment uses illustrative resource
coefficients and simplified fabric models.

Advance reservations may introduce
artificial waiting.

The scheduler's estimates do not include
future request arrivals.

The resource condition is sampled at
request arrival rather than continuously.

Network and DMA bandwidths are simplified.

Workload traces are reused.

Request instances are not independent
statistical observations.

The experimental results cannot establish
physical accelerator performance.

## 26. Experimental Results

Pending pilot execution and verification.

No performance improvements are claimed
before experimental evidence is available.

## 27. Conclusion

Pending full experimental evaluation.

The experiment will assess whether the
additional complexity of multi-objective
scheduling provides measurable benefits
relative to simpler scheduling strategies.

Negative findings will be retained.

## 28. Future Work

Potential extensions include:

- Stage-ready event-driven simulation.
- Continuous bandwidth variation.
- Resource telemetry calibration.
- Scheduling weight optimization.
- Admission control.
- Multi-tenant resource isolation.
- Dynamic batching.
- Native scheduler benchmarking.
- Physical accelerator validation.
