# E09 - Infrastructure Processor Offloading

## 1. Research Identity

- Project: FabricLLM AI
- Experiment: E09
- Development stage: 14
- Researcher: Lohit Chandu Golli
- Research area: AI systems and infrastructure acceleration
- Evidence types: Analytical and simulated
- Status: Implementation pending experimental validation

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

Pending execution.

No experimental findings are claimed before
successful pilot and full workflow validation.

---

## 29. Research Conclusion

Pending experimental evidence.

E09 is intended to investigate infrastructure
offloading trade-offs through reproducible
analytical models and matched simulations.

Any future performance claims must remain
conditional on the implemented assumptions
and documented verification scope.
