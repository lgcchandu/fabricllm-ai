# E09 - Infrastructure Processor Offloading

## 1. Research Identity

- Project: FabricLLM AI
- Experiment: E09
- Development stage: 14
- Researcher: Lohit Chandu Golli
- Research area: AI systems and infrastructure acceleration
- Evidence types: Analytical and simulated
- Status: Full experiment completed; independent full audit limited to reports

---

## 2. Research Objective

E09 investigates the performance trade-offs associated
with moving infrastructure processing from host CPUs
to modeled infrastructure processing units (IPUs)
and data processing units (DPUs).

The experiment evaluates whether offloading can reduce
host CPU service demand while maintaining acceptable
response latency, throughput and resource utilization.

No physical IPU or DPU hardware is required or measured.

---

## 3. Research Questions

- RQ1: How much modeled host CPU service can offloading eliminate?
- RQ2: When does offload overhead exceed its benefits?
- RQ3: How does DMA bandwidth affect offload performance?
- RQ4: How does device processing capacity affect contention?
- RQ5: How does batching amortize submission costs?
- RQ6: Can adaptive offloading improve execution decisions?
- RQ7: How does offered load influence tail latency?

---

## 4. Research Hypotheses

H1: Infrastructure offloading can reduce host CPU
service demand under selected model configurations.

H2: Submission, completion and DMA overhead may make
offloading unfavorable for small payloads.

H3: Increasing DMA bandwidth may reduce exposed
offload service costs.

H4: Batching can reduce amortized host service demand
while increasing batch formation or completion delay.

H5: Increasing processing capacity can reduce queueing
when the corresponding resource is a bottleneck.

H6: Adaptive execution can avoid selected unfavorable
offload decisions.

H7: Host service reductions do not necessarily produce
proportional throughput or tail-latency improvements.

These hypotheses are not experimental conclusions.

---

## 5. Execution Architecture

```mermaid
flowchart TD
    A[Matched Workload Trace] --> B[Execution Policy]
    B --> C[Host Processing]
    B --> D[Batch Formation]
    D --> E[Host Submission]
    E --> F[IPU Batch Setup]
    F --> G[DMA Transfer]
    G --> H[IPU Processing]
    C --> I[Shared Network]
    H --> I
    I --> J[Propagation]
    J --> K[Host Path Completion]
    J --> L[Offload Completion Barrier]
    L --> M[Host Completion]
    K --> N[Evaluation]
    M --> N
    N --> O[Statistical Analysis]
    O --> P[Artifact Verification]
```

---

## 6. Execution Policies

### Host Only

All infrastructure operations execute on modeled
host CPU resources before network transfer.

This is the matched baseline.

### Full Offload

Every request is submitted individually to the
modeled infrastructure processor.

### Batched Offload

Requests share host submission, IPU batch setup
and host completion overhead.

Batches are dispatched when the maximum batch size
is reached or the formation timeout expires.

Completion waits for every member of the batch.

### Adaptive Offload

The scheduler estimates host and offload completion
times using currently active and queued operations.

The offload path is selected when its estimated
completion advantage exceeds the configured margin.

The estimate does not know future arrivals or all
future downstream operations.

---

## 7. Host CPU Model

Default parameters:

| Parameter | Value |
|---|---:|
| Host cores | 4 |
| Setup cost | 5 microseconds |
| Processing cost | 0.1 microseconds/KiB |
| Memory bandwidth | 400 Gbps |
| Intermediate copies | 2 |
| Submission cost | 3 microseconds |
| Completion cost | 2 microseconds |
| Descriptor cost | 0.25 microseconds |

Host service demand:

```text
Host service =
    Setup cost
  + Payload processing cost
  + Blocking memory copy cost
```

Memory copy time:

```text
Copy time in microseconds =
    Copied bytes * 8
    / (Memory bandwidth in Gbps * 1000)
```

Host memory copy time is treated as blocking CPU
service in this simplified baseline.

Shared memory bandwidth contention is not modeled.

---

## 8. DMA Model

Default parameters:

| Parameter | Value |
|---|---:|
| Bandwidth per engine | 200 Gbps |
| Efficiency | 0.85 |
| DMA engines | 1 |
| Setup cost | 2 microseconds |
| Descriptor capacity | 1048576 bytes |
| Descriptor overhead | 0.1 microseconds |
| Traversals | 1 |

DMA serialization:

```text
DMA serialization in microseconds =
    Transferred bytes * 8
    / (Bandwidth in Gbps * Efficiency * 1000)
```

DMA total service:

```text
DMA service =
    Setup cost
  + Serialization cost
  + Descriptor overhead
```

Multiple DMA engines increase modeled concurrency.

Each engine has its own modeled bandwidth.

A shared upstream PCIe bandwidth limit is not modeled.

---

## 9. Infrastructure Processor Model

| Parameter | Value |
|---|---:|
| Processing engines | 2 |
| Request setup cost | 2 microseconds |
| Processing cost | 0.015 microseconds/KiB |
| Batch setup cost | 1 microsecond |

Per-request device service:

```text
Device service =
    Request setup
  + Payload processing
```

Batch setup is modeled as a separate device operation.

These coefficients are illustrative and are not
derived from physical hardware measurements.

---

## 10. Batch Accounting

Host submission service for a batch:

```text
Submission service =
    Fixed submission cost
  + Batch size * Descriptor cost
```

Host completion service for a batch:

```text
Completion service =
    Fixed completion cost
  + Batch size * Descriptor cost
```

Shared service is attributed equally to batch members
for aggregate resource accounting.

Individual request latency includes actual shared
operation duration and any completion barrier delay.

Amortized analytical service cost must not be
interpreted as individual batch response latency.

---

## 11. Network Model

The network is a single serialized shared resource.

Default parameters:

- Bandwidth: 100 Gbps
- Efficiency: 0.85
- Propagation latency: 1 microsecond

Network serialization is calculated from payload size
and effective bandwidth.

Propagation occurs after serialization and does not
occupy the serialized network resource.

The model excludes detailed packetization, retransmission,
congestion control and full-duplex directional scheduling.

---

## 12. KV-Cache Payload

The reference model contains:

- 24 transformer layers
- 2 key-value heads
- Head dimension 64
- Batch size 1

```text
KV-cache bytes =
    2 * Layers
      * KV heads
      * Head dimension
      * Sequence length
      * Batch size
      * Bytes per element
```

FP32 requires 24576 bytes per token.

FP16 requires 12288 bytes per token.

The model excludes precision conversion overhead,
allocator fragmentation and model-quality effects.

---

## 13. Discrete-Event Simulation

Independent resource pools represent:

- Host CPU cores
- DMA engines
- Infrastructure processor engines
- Shared network link

Each resource maintains a FIFO queue.

Events are processed chronologically.

Resource operations are submitted only after their
dependencies have completed.

Increasing resource counts changes simulated service
capacity rather than merely changing worker labels.

Host submission and completion share the same CPU pool.

---

## 14. Workload Generation

The experiment uses open-loop exponential arrivals.

Supported workload distributions:

- Uniform sequence-length selection
- Mixed short and long sequence lengths
- Alternating bursty arrival phases

Mixed workloads select short requests with
probability 0.7 and long requests with probability 0.3.

Bursty workloads alternate between rate multipliers
of 2 and 2/3.

Independent seeded random generators control
sequence lengths and arrival intervals.

The reference arrival rate uses the minimum of
expected FP32 host capacity and network capacity.

```text
Reference capacity =
    min(Host capacity, Network capacity)

Target arrival rate =
    Reference capacity * Offered load
```

FP32 and FP16 workloads share arrival timestamps
within otherwise matched configurations.

Realized finite-trace utilization may differ from
the nominal offered load.

---

## 15. Analytical Experiment Matrix

| Factor | Full Values |
|---|---|
| Payload | 4 KiB to 256 MiB |
| DMA bandwidth | 50, 100, 200, 400 Gbps |
| Batch size | 1, 4, 8, 16 |

Pilot configurations: 12.

Full configurations: 96.

---

## 16. Contention Resource Profiles

| Profile | Host Cores | DMA Engines | IPU Engines |
|---|---:|---:|---:|
| host_constrained | 1 | 1 | 2 |
| host_two_cores | 2 | 1 | 2 |
| balanced | 4 | 1 | 2 |
| host_rich | 8 | 1 | 2 |
| ipu_constrained | 4 | 1 | 1 |
| ipu_rich | 4 | 1 | 4 |
| dma_rich | 4 | 2 | 2 |

These are selected sensitivity profiles rather than
a complete factorial resource-capacity matrix.

---

## 17. Full Contention Factors

- Resource profiles: 7
- DMA bandwidth: 50, 200, 400 Gbps
- Network bandwidth: 25, 100, 400 Gbps
- Precision: FP32 and FP16
- Offered load: 0.5, 0.9, 1.2
- Distribution: uniform, mixed, bursty
- Seeds: 42 through 46
- Requests per trace: 200
- Batch size: 8
- Batch timeout: 25 microseconds

---

## 18. Planned Experimental Coverage

| Component | Pilot | Full |
|---|---:|---:|
| Analytical configurations | 12 | 96 |
| Host baseline executions | 8 | 5670 |
| Full offload executions | 8 | 5670 |
| Batched offload executions | 8 | 5670 |
| Adaptive offload executions | 8 | 5670 |
| Matched comparisons | 24 | 17010 |
| Matched request pairs | 960 | 3402000 |
| Simulation executions | 32 | 22680 |
| Total executions | 44 | 22776 |

These are planned design counts.

Baseline executions are repeated across some DMA
and device configurations that do not affect
host-only execution.

Identical workload traces are reused.

The comparison counts and matched request pairs
must not be treated as independent observations.

---

## 19. Evaluation Metrics

### Latency

- Mean response latency
- P50 response latency
- P95 response latency
- P99 response latency
- Mean resource queueing
- Mean batch formation delay

### Resource Efficiency

- Host CPU service demand
- DMA service demand
- Infrastructure processor service demand
- Network service demand
- Resource utilization
- Intermediate host-copy bytes
- DMA-transferred bytes

### Throughput

- Requests per second
- Payload throughput
- Workload completion window
- Common-window request throughput

### Policy Behavior

- Offloaded request count
- Host-executed request count
- Offload fraction
- Batch membership

---

## 20. Matched Evaluation

Every candidate receives the same workload trace
as its corresponding host-only baseline.

Matched request identifiers, payload sizes and
arrival timestamps must agree exactly.

For lower-is-better metrics:

```text
Improvement percentage =
    100 * (Baseline - Candidate) / Baseline
```

For higher-is-better metrics:

```text
Improvement percentage =
    100 * (Candidate - Baseline) / Baseline
```

Undefined percentage improvements are represented
as null.

---

## 21. Statistical Methodology

Descriptive statistics include:

- Arithmetic mean
- Sample standard deviation
- Minimum and maximum
- Improved configuration count
- Regressed configuration count
- Tied configuration count
- Undefined metric count

A tolerance of 1e-9 percentage points is used
for descriptive tie classification.

Pooled statistics span multiple configurations.

They are not independent seed-level uncertainty
estimates.

No statistical significance claims are made.

---

## 22. Planned Research Figures

1. dma_bandwidth_sensitivity
2. batch_amortization
3. host_service_reduction
4. tail_latency_comparison
5. throughput_comparison
6. offered_load_sensitivity
7. resource_utilization
8. adaptive_offload_fraction

Each figure is exported in PNG and PDF format.

Expected figure files: 16.

---

## 23. Verification

The verification pipeline checks:

- Configuration SHA-256 fingerprint
- Exact analytical factorial inventory
- Independent analytical cost calculations
- Exact baseline and candidate factorial inventories
- Workload fingerprints
- Request identity and payload conservation
- Resource operation ordering
- Resource non-overlap
- Resource service accounting
- Batch membership and completion barriers
- Batch formation timeout
- Latency distribution calculations
- Matched percentage improvements
- Common-window throughput
- Selected pooled statistics
- Artifact inventory and SHA-256 fingerprints

The verifier does not independently regenerate every
workload or replay every adaptive policy decision.

Software consistency does not establish physical
model accuracy.

---

## 24. Reproduction

Run regression tests:

```bash
python -m pytest tests -v
```

Run pilot experiment:

```bash
python -m experiments.run_e09 \
  --mode pilot \
  --output-dir results/e09-pilot

python -m experiments.analyze_e09 \
  --output-dir results/e09-pilot

python -m experiments.verify_e09 \
  --output-dir results/e09-pilot
```

Run full experiment:

```bash
python -m experiments.run_e09 \
  --mode full \
  --output-dir results/e09-full

python -m experiments.analyze_e09 \
  --output-dir results/e09-full

python -m experiments.verify_e09 \
  --output-dir results/e09-full
```

Output directories must be empty before execution.

GitHub Actions workflow:

`.github/workflows/research-offload.yml`

Workflow name:

`Research - Infrastructure Offloading`

---

## 25. Implementation Inventory

| File | Responsibility |
|---|---|
| offload/__init__.py | Package initialization |
| offload/host_model.py | Host CPU service model |
| offload/dma_model.py | DMA transfer model |
| offload/ipu_model.py | Device processing model |
| offload/offload_policy.py | Execution policies |
| offload/offload_scheduler.py | Discrete-event scheduler |
| configs/e09_experiment.json | Experiment configuration |
| experiments/run_e09.py | Workload and experiment execution |
| experiments/analyze_e09.py | Statistics and visualization |
| experiments/verify_e09.py | Software verification |
| tests/test_infrastructure_offload.py | Regression tests |
| research/E09_INFRASTRUCTURE_OFFLOAD.md | Research documentation |
| .github/workflows/research-offload.yml | Automated workflow |

---

## 26. Scientific Limitations

- No physical IPU or DPU measurements.
- Illustrative service coefficients.
- Simplified host memory copy accounting.
- Independent bandwidth per DMA engine.
- No shared host memory bandwidth contention.
- No detailed hardware instruction execution.
- No real DMA transactions.
- No physical GPU inference.
- No application CPU workload competing with infrastructure work.
- No detailed network packetization.
- No full-duplex network model.
- No energy or power measurements.
- Approximate adaptive completion estimates.
- Fixed batch completion barrier.
- No model-quality evaluation.
- Reused baseline executions.
- Non-independent matched request pairs.
- No statistical significance claims.

---

## 27. Acceptance Criteria

- Existing regression suite remains passing.
- New E09 tests pass.
- Zero test failures, errors or skips.
- Pilot matrix completes.
- Full matrix completes.
- Exact experimental inventories match.
- Resource accounting is conserved.
- Matched workload verification passes.
- Statistical reports are generated.
- Sixteen research figure files are generated.
- SHA-256 artifact manifest is generated.
- Negative findings are documented.
- Scientific limitations are preserved.

---

## 28. Experimental Results

### 28.1 Execution Status

The pilot and full experiments completed successfully.

Full execution date: December 14, 2026.

Execution commit:

    d108e33ed9fdb8ad6934a33fb747b133fa93258e

Regression results:

- Tests: 788.
- Passed: 788.
- Failures: 0.
- Errors: 0.
- Skipped: 0.
- Full regression duration: 7.459 seconds.

### 28.2 Experimental Coverage

| Component | Pilot | Full |
|---|---:|---:|
| Analytical configurations | 12 | 96 |
| Baseline executions | 8 | 5670 |
| Candidate executions | 24 | 17010 |
| Matched comparisons | 24 | 17010 |
| Matched request pairs | 960 | 3402000 |
| Unique workload traces | 8 | 1080 |
| Total executions | 44 | 22776 |
| Research figure files | 16 | 16 |

### 28.3 Analytical Findings

All 96 analytical configurations reduced modeled
host CPU service demand.

Mean host service reduction: 90.111393%.

Maximum host service reduction: 99.997801%.

Mean amortized cost reduction: 12.228044%.

Maximum amortized cost reduction: 72.187099%.

Amortized cost outcomes:

- Improved: 62.
- Regressed: 34.
- Tied: 0.

The worst analytical configuration increased
amortized service cost by 105.451842%.

These findings demonstrate the distinction between
host service demand and total offloading cost.

### 28.4 Simulation Findings

| Metric | Full Offload | Batched | Adaptive |
|---|---:|---:|---:|
| Host service reduction | 99.32% | 99.34% | 53.83% |
| Mean response reduction | -379.59% | -381.93% | 20.07% |
| P50 response reduction | -504.11% | -507.46% | 20.72% |
| P95 response reduction | -295.56% | -296.45% | 18.56% |
| P99 response reduction | -262.06% | -262.77% | 17.05% |
| Throughput improvement | -6.48% | -6.49% | 1.31% |
| Queueing reduction | -2382.61% | -2382.76% | 15.00% |

Positive values favor the candidate.

Negative values indicate regressions relative to
the matched host-only baseline.

### 28.5 Policy Outcome Distribution

| Policy | Improved | Regressed | Tied |
|---|---:|---:|---:|
| Full offload | 3297 | 2373 | 0 |
| Batched offload | 3240 | 2430 | 0 |
| Adaptive offload | 3716 | 64 | 1890 |

Adaptive offloading improved or preserved mean
response latency in 98.87% of evaluated
configurations.

The adaptive policy also recorded:

- 3779 throughput improvements.
- Zero throughput regressions.
- 1891 throughput ties.
- Mean offload fraction of 42.8442%.

These results describe the tested configurations
and are not production reliability guarantees.

### 28.6 Best Configuration

Comparison C002277 achieved the largest mean
response latency reduction.

Configuration:

- Policy: adaptive offload.
- Host cores: 1.
- DMA engines: 1.
- IPU engines: 2.
- DMA bandwidth: 400 Gbps.
- Network bandwidth: 400 Gbps.
- Precision: FP32.
- Offered load: 1.2.
- Distribution: mixed.
- Seed: 45.
- Offload fraction: 90%.

Mean response latency:

- Baseline: 29515.517882 microseconds.
- Candidate: 523.103069 microseconds.
- Reduction: 98.227702%.

Additional outcomes:

- P95 response reduction: 97.246482%.
- P99 response reduction: 96.733566%.
- Host service reduction: 96.679893%.
- Host-copy reduction: 97.222222%.
- Throughput improvement: 40.834485%.

This selected configuration illustrates the
potential benefits of relieving a modeled
host CPU bottleneck.

### 28.7 Worst Configuration

Comparison C008015 produced the largest mean
response latency regression.

Configuration:

- Policy: batched offload.
- Host cores: 8.
- DMA engines: 1.
- IPU engines: 2.
- DMA bandwidth: 50 Gbps.
- Network bandwidth: 400 Gbps.
- Precision: FP16.
- Offered load: 0.9.
- Distribution: uniform.
- Seed: 43.

Mean response latency:

- Baseline: 958.560462 microseconds.
- Candidate: 78966.643125 microseconds.
- Increase: 8138.045098%.

Additional outcomes:

- Host service reduction: 99.306734%.
- Throughput reduction: 72.505473%.
- DMA utilization: 99.505543%.
- IPU utilization: 4.006575%.

The result is consistent with a bottleneck
shifting from host processing to DMA capacity.

### 28.8 Batching Findings

The pilot batches contained one request each.

Consequently, pilot batching introduced waiting
without reducing fixed submission overhead
relative to individual offloading.

In the full experiment, average host service
reduction increased from 99.3156% to 99.3377%
when batching was enabled.

This is an additional reduction of approximately
0.0221 percentage points.

The observed additional benefit was limited.

The complete full batch membership distribution
was unavailable for independent review.

A dedicated batch-size and timeout sensitivity
study would be required to establish more
general batching conclusions.

---

## 29. Research Conclusion

E09 demonstrates that infrastructure offloading
must be evaluated through system-level resource
and latency trade-offs.

Unconditional offloading substantially reduced
modeled host CPU service demand.

However, DMA contention and additional processing
overhead produced significant latency regressions
in selected configurations.

Adaptive offloading achieved a more favorable
average balance between host CPU savings,
response latency and throughput.

The results motivate scheduling policies that
consider resource availability and execution
cost jointly rather than selecting offloading
unconditionally.

No physical IPU, DPU, DMA or network hardware
performance claims are made.

---

## 30. Research Hypothesis Assessment

### H1 - Host CPU Service Reduction

Supported within the implemented model.

All analytical configurations reduced modeled
host CPU service demand.

### H2 - Offloading Overhead

Supported within the evaluated analytical matrix.

Thirty-four analytical configurations increased
total amortized service cost.

A detailed payload-specific analysis is required
to isolate small-payload effects.

### H3 - DMA Bandwidth Sensitivity

Supported by the analytical model structure.

The simulation results also demonstrate
unfavorable outcomes under selected
DMA-constrained configurations.

### H4 - Batching Trade-offs

Partially supported.

Analytical batching amortizes fixed overhead.

The evaluated simulation workloads demonstrated
limited additional average host service savings.

General batching effectiveness remains unresolved.

### H5 - Processing Capacity

The resource-capacity model enables evaluation
of contention sensitivity.

A dedicated matched capacity-effect analysis
is required for a stronger empirical assessment.

### H6 - Adaptive Execution

Supported within the evaluated simulation matrix.

Adaptive execution improved or preserved mean
response latency in 98.87% of configurations.

### H7 - CPU Savings and System Performance

Supported within the implemented model.

The worst batched configuration reduced host
service demand by 99.31% while increasing
mean response latency by 8138.05%.

These assessments are descriptive rather than
statistical hypothesis tests.

---

## 31. Verification Scope and Reproducibility

### Automated Verification

The GitHub Actions workflow reported successful
completion of the E09 verification pipeline.

The verification pipeline checks experimental
inventories, analytical formulas, matched
workloads, resource accounting and selected
statistical calculations.

### Independent Review

The pilot artifacts were available for review.

For the full experiment, independent review
was limited to:

- Configuration snapshot.
- Regression test reports.
- Analytical results.
- Contention metrics CSV.
- Statistical report.
- Verification report.
- Available manifest entries.
- Research figure inventory.

The full raw-data archive was unavailable.

Consequently, independent verification of
every full raw-data checksum, resource history,
batch membership and adaptive decision was
not performed.

The simulator was not independently rerun
during the reports-only audit.

### Scientific Interpretation

Software consistency verification does not
establish physical hardware accuracy.

The experimental coefficients remain
illustrative.

The results should be interpreted as a
reproducible simulation study rather than
a physical infrastructure benchmark.

---

## 32. Future Research Direction

E09 motivates the development of adaptive
fabric scheduling across multiple
infrastructure resources.

Future experiments should investigate:

- Resource-aware path selection.
- Dynamic DMA scheduling.
- Network congestion awareness.
- Queue-aware infrastructure placement.
- Dynamic batching.
- Host and device load balancing.
- Scheduling fairness.
- Tail latency optimization.
- Resource capacity sensitivity.
- Robustness under workload changes.

The next development stage is:

Stage 15 - Adaptive Fabric Scheduling.

The next experiment should compare adaptive
scheduling against matched static baselines
while retaining reproducible workload traces
and explicit scientific limitations.
