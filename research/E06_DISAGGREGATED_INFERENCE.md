# E06 — Disaggregated LLM Inference

## Research Metadata

- Project: FabricLLM AI
- Researcher: Lohit Chandu Golli
- Experiment ID: E06
- Development Stage: 11
- Research status: Proposed
- Evidence classification: Discrete-event simulation
- Date initiated: December 7, 2026

## 1. Background

Large language model inference consists of two major
computational phases: prefill and autoregressive decode.

Prefill processes the input prompt and constructs the
initial key-value cache.

Decode generates output tokens autoregressively while
reusing and extending the key-value cache.

These phases exhibit different computational and memory
access characteristics.

Colocated inference executes both phases within the
same compute worker.

Disaggregated inference separates prefill and decode
into independently scheduled worker pools.

Although disaggregation enables independent resource
allocation, it introduces additional communication,
queueing and coordination costs.

This study investigates these trade-offs through a
controlled discrete-event simulation.

## 2. Research Objectives

1. Implement a colocated inference baseline.

2. Implement independently scheduled prefill and
   decode worker pools.

3. Integrate logical KV-cache transfer costs using
   existing FabricLLM interconnect models.

4. Evaluate the effects of worker allocation,
   workload intensity and cache storage precision.

5. Characterize latency, throughput, goodput and
   resource utilization.

6. Identify conditions under which disaggregation
   improves or degrades inference performance.

## 3. Research Questions

### RQ06.1

Under what workload conditions does disaggregated
inference outperform colocated inference?

### RQ06.2

How does the allocation of compute workers between
prefill and decode influence performance?

### RQ06.3

How much additional latency is introduced by
KV-cache communication?

### RQ06.4

How does reduced-precision KV-cache storage influence
transfer latency and fabric contention?

### RQ06.5

How sensitive is disaggregated inference performance
to interconnect bandwidth?

### RQ06.6

How does workload variability affect tail latency,
queueing and worker utilization?

## 4. Research Hypotheses

### H1 — Independent Scheduling

Disaggregated inference may improve resource
utilization under heterogeneous workloads by
allowing independent scheduling of prefill
and decode operations.

### H2 — Communication Overhead

KV-cache communication may offset the benefits
of disaggregation when transfer bandwidth is
limited or prompt lengths are large.

### H3 — Reduced-Precision Transfer

FP16 KV-cache storage may reduce communication
overhead relative to FP32 storage under matched
logical workloads.

### H4 — Worker Allocation

Performance may depend on the balance between
prefill and decode compute capacity.

An inappropriate worker allocation may create
additional queueing bottlenecks.

### H5 — Workload Intensity

The relative performance of colocated and
disaggregated inference may change as offered
load increases.

These hypotheses are proposed research questions,
not established experimental findings.

## 5. System Architecture

```mermaid
flowchart TD
    A[Inference Workload] --> B{Architecture}

    B --> C[Colocated Worker Pool]
    C --> D[Prefill and Decode]

    B --> E[Prefill Worker Pool]
    E --> F[KV-Cache Transfer Fabric]
    F --> G[Decode Worker Pool]

    D --> H[Performance Evaluation]
    G --> H

    H --> I[Latency and Throughput]
    H --> J[Resource Utilization]
    H --> K[Communication Analysis]
```

## 6. Colocated Baseline

The colocated baseline uses a shared pool of
compute workers.

Each request is assigned to an available worker.

The worker executes prefill followed by decode.

The request retains its assigned worker until
completion.

No inter-worker KV-cache transfer is required.

The initial baseline does not implement continuous
batching or token-level preemption.

## 7. Disaggregated Architecture

The disaggregated architecture consists of:

- Request arrival queue
- Prefill worker pool
- Shared KV-cache transfer fabric
- Decode worker pool
- Request completion tracker
- Performance evaluation subsystem

A request first enters the prefill queue.

After prefill completes, its logical KV-cache
payload is transferred through the modeled fabric.

After transfer completion, the request becomes
eligible for decode scheduling.

The decode worker generates the remaining output
tokens and completes the request.

## 8. Compute Service-Time Model

Prefill and decode service times will be represented
using configurable timing functions.

The initial timing model will be informed by
previous FabricLLM inference measurements where
the required raw measurements are available.

Any extrapolation beyond measured prompt lengths
or generation lengths must be explicitly documented.

The same compute timing assumptions must be used
for both inference architectures unless an
experiment explicitly investigates specialization.

The simulator does not execute actual transformer
inference for each synthetic request.

## 9. KV-Cache Communication Model

Logical KV-cache payload size is calculated using:

KV bytes = 2 × layers × batch size × sequence length
           × KV heads × head dimension
           × bytes per element

The reference model configuration is:

- Transformer layers: 24
- KV attention heads: 2
- Head dimension: 64
- FP32 bytes per element: 4
- FP16 bytes per element: 2

The resulting logical cache sizes are:

- FP32: 24 KiB per sequence token per batch element
- FP16: 12 KiB per sequence token per batch element

Communication cost will use the existing PCIe
analytical model and shared-fabric scheduling
principles developed during E05.

The fabric must account for serialization time,
fixed transfer latency and queueing contention.

FP16 conversion overhead will be excluded from
the initial model and subsequently evaluated
through configurable sensitivity analysis.

## 10. Experimental Variables

### Independent Variables

- Inference architecture
- Total compute worker count
- Prefill/decode worker allocation
- Prompt length
- Output length
- Cache storage precision
- Offered load
- Workload distribution
- Interconnect bandwidth
- Random seed

### Dependent Variables

- Time to first token
- Time per output token
- End-to-end latency
- P50, P95 and P99 latency
- Request throughput
- Token throughput
- SLO goodput
- Prefill worker utilization
- Decode worker utilization
- Fabric utilization
- Queueing latency
- KV-cache transfer volume
- Communication latency

### Controlled Variables

- Logical request workload
- Request arrival trace
- Total compute worker budget
- Reference compute timing model
- Model architecture
- Random seed
- Metric definitions

## 11. Metric Definitions

### Time to First Token

TTFT is the elapsed time between request arrival
and production of the first output token.

The simulator must explicitly identify where the
first token is generated.

### Time per Output Token

For requests generating at least two output tokens:

TPOT = (completion time - first token time)
       / (output token count - 1)

### End-to-End Latency

E2E latency = completion time - arrival time

### Request Throughput

Request throughput = completed requests
                     / observation duration

### Token Throughput

Token throughput = generated output tokens
                   / observation duration

### Worker Utilization

Worker utilization = total worker busy time
                     / total available worker time

### Goodput

Goodput measures completed requests satisfying
predefined latency objectives per unit time.

Latency objectives must be declared before the
full experiment is executed.

## 12. Experimental Fairness

Colocated and disaggregated configurations must
use matched logical request traces.

Both architectures must receive the same total
compute worker budget.

Worker specialization must not introduce artificial
performance advantages into the baseline comparison.

Offered load must be defined relative to a common
reference capacity.

The same request arrival process must be preserved
across matched precision comparisons.

Worker allocation configurations that produce
empty prefill or decode pools are invalid.

The full experiment must distinguish architecture
effects from precision and bandwidth effects.

## 13. Validation Requirements

The simulator must verify:

- Unique request identifiers
- Valid request arrival timestamps
- Nonnegative service durations
- Correct processing-stage ordering
- No overlapping execution on individual workers
- No overlapping transfers on the shared fabric
- Correct logical KV-cache payload calculation
- Request conservation
- Output token conservation
- Valid completion timestamps
- Consistent latency decomposition
- Resource utilization within valid bounds
- Reproducibility under fixed random seeds
- Matched traces across comparison groups

Analytical single-request cases must be evaluated
before running larger synthetic workloads.

## 14. Experimental Procedure

### Phase A — Unit Validation

Validate timing functions, request structures,
worker scheduling and communication accounting.

### Phase B — Integration Validation

Validate complete request execution through
colocated and disaggregated architectures.

### Phase C — Pilot Experiment

Run a small deterministic experimental matrix.

Inspect raw records and independently recompute
selected performance metrics.

### Phase D — Full Experiment

Execute the validated experimental matrix using
multiple random seeds.

Preserve raw records, configuration metadata,
environment details and test reports.

### Phase E — Results Analysis

Compare matched configurations.

Report both favorable and unfavorable outcomes.

Analyze latency, throughput, utilization and
communication trade-offs.

## 15. Threats to Validity

- Synthetic workloads may not represent production
  LLM serving traffic.
- Compute timing functions are approximations.
- CPU-based timing measurements do not establish
  GPU inference performance.
- The fabric is a modeled shared communication
  resource rather than physical hardware.
- Initial experiments exclude continuous batching.
- Initial experiments exclude token-level preemption.
- KV-cache memory capacity constraints are not
  included in the initial scheduler.
- Precision conversion and quality effects require
  separate evaluation.
- Hardware specialization is not established.
- Results are configuration-specific.

## 16. Expected Deliverables

- Colocated inference simulator
- Disaggregated inference simulator
- Prefill and decode worker models
- KV-cache transport model
- Deterministic workload generator
- Performance evaluation metrics
- Regression and integration tests
- Automated experiment workflow
- Pilot experimental artifacts
- Full experimental artifacts
- Research results and visualizations

## 17. Completion Criteria

E06 is complete only when:

1. Both inference architectures are implemented.
2. Automated tests pass.
3. Matched workloads are verified.
4. Pilot experiment records are validated.
5. Full experiments complete successfully.
6. Reported metrics are independently checked.
7. Research limitations are documented.
8. Results are committed to the repository.

## 18. Research References

The following research directions will inform
subsequent literature review:

- DistServe: Disaggregating Prefill and Decoding
  for Goodput-optimized Large Language Model Serving.
- Splitwise: Efficient Generative LLM Inference
  Using Phase Splitting.
- vLLM and PagedAttention.
- Sarathi-Serve and chunked prefill scheduling.

Formal bibliographic references will be verified
and added during the literature review.

## 19. Research Disclosure

This document describes a proposed independent
research experiment.

No experimental results are claimed at this stage.

The project is not affiliated with Intel or any
commercial hardware vendor.

The planned evaluation is a software-based
simulation and does not establish physical
accelerator, CXL, RDMA, IPU or DPU performance.
