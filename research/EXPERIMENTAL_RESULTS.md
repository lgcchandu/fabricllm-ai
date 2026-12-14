# FabricLLM AI - Experimental Research Results

## 1. Research Identity

- Project: FabricLLM AI
- Researcher: Lohit Chandu Golli
- Research area: AI systems, memory architecture and distributed inference
- Research status: Active independent research
- Latest completed experiment: E08
- Development stage: 13
- Last updated: December 14, 2026

---

## 2. Evidence Classification

FabricLLM AI distinguishes three categories of experimental evidence.

### Measured

Results obtained by executing software benchmarks on the recorded CPU execution environment.

### Analytical

Results calculated from mathematical performance models using explicitly defined assumptions and coefficients.

### Simulated

Results obtained by executing synthetic workloads against modeled resources, scheduling policies and timing functions.

Analytical and simulated results must not be interpreted as physical hardware measurements.

---

## 3. Experimental Inventory

| Experiment | Evidence Type | Executions |
|---|---|---:|
| E01 - Inference profiling | Measured | 45 |
| E02 - KV-cache migration | Measured | 90 |
| E03 - Native memory benchmarking | Measured | 400 |
| E04 - Memory hierarchy | Simulated | 360 |
| E05-A - PCIe | Analytical | 324 |
| E05-B - Fabric scheduling | Simulated | 360 |
| E05-C - CXL | Analytical | 90 |
| E06 - Disaggregated inference | Simulated | 1,080 |
| E07 - Distributed communication | Analytical | 1,130 |
| E08 - RDMA communication | Analytical / simulated | 14,040 |
| **Total** | | **17,919** |

### Cumulative Evidence

| Evidence Type | Executions |
|---|---:|
| Measured | 535 |
| Simulated | 14,400 |
| Analytical | 2,984 |
| **Total** | **17,919** |

Pilot experiments and warmup runs are excluded.

These totals are execution counts, not independent statistical sample sizes.

---

## 4. E01 - Transformer Inference Profiling

### Objective

Characterize inference latency, generation throughput and KV-cache memory consumption across synthetic prompt and output lengths.

### Methodology

- Qwen2.5-Coder-0.5B-Instruct
- 494,032,768 parameters
- CPU-based FP32 inference
- 15 experimental configurations
- 45 measured runs

### Metrics

- Prefill latency
- Time to first token
- Time per output token
- Generation throughput
- Process memory consumption
- KV-cache size

### Limitations

The experiment characterizes a CPU-based software inference environment rather than production GPU serving infrastructure.

---

## 5. E02 - KV-Cache Migration

### Objective

Evaluate the storage and local migration costs of FP32 and FP16 KV-cache representations.

### Methodology

- 30 experimental configurations
- 90 measured runs
- Matched FP32 and FP16 trials
- Serialization and deserialization
- Integrity verification
- FP32 restoration before continuation decoding

### Findings

| Metric | Result |
|---|---:|
| Maximum serialized payload reduction | 49.99% |
| Maximum median local round-trip latency reduction | 37.47% |
| FP16 trials with exact generated-output agreement | 45/45 |

### Interpretation

Reduced-precision cache storage can decrease local serialization and restoration costs.

The experiment does not measure physical network migration or establish general model-quality preservation.

---

## 6. E03 - Native Memory Benchmarking

### Objective

Characterize the influence of working-set size, access patterns and thread parallelism on application-level memory performance.

### Methodology

- C++17
- CMake
- Sequential reads
- Sequential writes
- Memory copying
- Dependent pointer-chasing
- One, two and four threads
- Working sets from 16 KiB to 128 MiB

### Coverage

- 80 configurations
- 400 measured runs
- 80 warmup runs excluded from evidence totals

### Findings

Maximum observed median bandwidth scaling:

- Workload: Sequential read
- Working set: 1 MiB
- Threads: Four
- Relative baseline: One thread
- Scaling: Approximately 2.36x

### Limitations

Effective application-level bandwidth is not equivalent to measured physical memory bus bandwidth.

Virtualized execution environments can introduce performance variability.

---

## 7. E04 - Heterogeneous Memory Hierarchy

### Objective

Evaluate modeled memory placement and eviction policies across heterogeneous memory tiers.

### Memory Tiers

- SRAM
- HBM
- Host DRAM
- CXL-attached memory

### Policies

- FIFO
- LRU
- LFU

### Coverage

- 360 simulations
- 720,000 synthetic memory access requests
- Five random seeds
- Uniform, Zipf and bursty access distributions
- FP32 and FP16 representations

### Findings

Maximum modeled total service cost reduction:

70.37%.

### Limitations

Memory capacities, bandwidths and latency coefficients are illustrative model assumptions.

The experiment does not establish physical heterogeneous memory performance.

---

## 8. E05 - Interconnect and Fabric Scheduling

### E05-A: PCIe

- 324 analytical configurations
- PCIe generations 3, 4 and 5
- x4, x8 and x16 lanes
- Payload efficiency and endpoint constraints

### E05-B: Shared Fabric Scheduling

- 360 simulations
- 72,000 transfer requests
- FIFO, SJF and Round Robin
- Multiple worker counts and offered loads
- Five random seeds
- Matched precision configurations

### E05-C: CXL

- 90 analytical configurations
- CXL Type 3 memory sensitivity
- Configurable bandwidth and access latency

### Selected Findings

For the selected FIFO configuration with 16 workers and 120% nominal FP32 offered load:

| Metric | Reduction |
|---|---:|
| Median mean response latency | 94.92% |
| Median mean queueing delay | 96.64% |

### Limitations

These findings characterize modeled shared-fabric behavior.

The model does not measure actual PCIe or CXL hardware.

---

## 9. E06 - Disaggregated Inference

### Objective

Evaluate static prefill/decode disaggregation against a matched colocated inference baseline.

### Methodology

Each matched comparison uses the same synthetic inference workload.

The disaggregated architecture separates:

1. Prefill execution.
2. KV-cache handoff.
3. Decode execution.

### Experimental Matrix

- Workers: 4, 8 and 16
- Prefill allocations: 25%, 50% and 75%
- Precisions: FP32 and FP16
- Offered loads: 0.5, 0.9 and 1.2
- Distributions: Uniform, mixed and bursty
- Seeds: 42, 43, 44, 45 and 46
- Requests per trace: 200

### Coverage

| Metric | Pilot | Full |
|---|---:|---:|
| Workload traces | 3 | 135 |
| Colocated executions | 6 | 270 |
| Disaggregated executions | 18 | 810 |
| Matched comparisons | 18 | 810 |
| Matched request pairs | 720 | 162,000 |
| Total executions | 24 | 1,080 |
| Passing regression tests | 564 | 564 |
| Research figure files | 10 | 10 |

### Full Results by Prefill Allocation

Positive percentages favor disaggregation.

| Metric | 25% Prefill | 50% Prefill | 75% Prefill |
|---|---:|---:|---:|
| Mean TTFT improvement | 9.75% | 55.42% | 56.92% |
| P95 TTFT improvement | 13.49% | 55.06% | 55.88% |
| Mean TPOT improvement | -252.86% | -1291.60% | -5690.99% |
| P95 E2E improvement | -25.78% | -201.19% | -1246.89% |
| Throughput improvement | -3.60% | -20.10% | -54.37% |
| Modeled standard goodput improvement | -39.02% | -70.96% | -96.81% |

### Results by Reference Offered Load

| Offered Load | Mean TTFT Improvement | Throughput Improvement |
|---|---:|---:|
| 0.5 | 10.49% | -12.03% |
| 0.9 | 44.44% | -30.20% |
| 1.2 | 67.16% | -35.83% |

### Overall Findings

- Mean TTFT improvement: 40.70%.
- Maximum mean TTFT improvement: 97.38%.
- Mean TTFT improvements: 668.
- Mean TTFT regressions: 114.
- Mean TTFT ties: 28.
- P95 TTFT improvements: 586.
- P95 TTFT regressions: 88.
- P95 TTFT ties: 136.
- Throughput improvements: 2.
- Throughput regressions: 808.

All 810 comparisons regressed in mean TPOT, P95 end-to-end latency and modeled standard goodput.

### Precision-Aware Handoff

| Precision | Mean Total Handoff Per 200-Request Trace |
|---|---:|
| FP32 | 17.810237 ms |
| FP16 | 8.940044 ms |

Modeled handoff latency reduction: 49.80%.

### Best Mean TTFT Configuration

- Record: comparison_00267
- Workers: 4
- Allocation: 3 prefill, 1 decode
- Precision: FP32
- Offered load: 1.2
- Distribution: Bursty
- Seed: 46
- Requests: 200

| Metric | Improvement |
|---|---:|
| Mean TTFT | 97.38% |
| P95 TTFT | 96.48% |
| Mean TPOT | -12189.82% |
| P95 E2E latency | -827.79% |
| Throughput | -69.98% |
| Modeled standard goodput | -92.49% |

### Interpretation

Disaggregation can reduce first-token latency while creating severe decode bottlenecks.

The best TTFT configuration is not necessarily the best overall inference architecture.

### Validation

- Passing regression tests: 564
- Failures: 0
- Errors: 0
- Skipped tests: 0
- Verified matched comparisons: 810
- Verified matched request pairs: 162,000

Recorded source revision:

`920f385a613576c8c92c9a8abfd7d773a59bdc78`

### Limitations

- Illustrative compute timing coefficients.
- Static worker allocation.
- No continuous batching.
- No token-level preemption.
- No KV-cache capacity constraints.
- Illustrative SLO targets.
- Reused baseline traces.
- No physical GPU validation.
- No statistical significance claims.

---

## 10. E07 - Distributed Communication

### Objective

Evaluate analytical collective communication costs and their influence on modeled distributed inference scaling.

### Communication Operations

- Point-to-point
- Ring all-reduce
- Tree all-reduce
- Ring all-gather
- Ring reduce-scatter

### Experimental Factors

- Workers: 2, 4, 8, 16 and 32
- Bandwidths: 25, 50, 100, 200 and 400 Gbps
- Payloads: 4 KiB to 256 MiB
- Precision: FP32 and FP16
- Compute/communication overlap: 0, 25, 50, 75 and 100%

### Coverage

| Metric | Pilot | Full |
|---|---:|---:|
| Collective configurations | 36 | 630 |
| Inference configurations | 32 | 500 |
| Total configurations | 68 | 1,130 |
| Regression tests passed | 614 | 614 |
| Research figure files | 8 | 8 |

### Collective Findings

The full experiment contains 150 matched ring/tree all-reduce comparisons.

Recorded outcomes:

- Ring favored: 120.
- Tree favored: 30.

Tree communication can reduce startup stages for smaller payloads.

Ring communication can reduce modeled critical-path data movement for larger payloads.

### Distributed Inference Interpretation

The analytical model separates:

- Ideal partitioned compute time
- Collective communication time
- Prescribed compute/communication overlap
- Exposed communication latency

The results are conditional on the model assumptions.

No physical distributed GPU scaling claim is established.

### Validation

Recorded source revision:

`6f6e8e31d7cda97446c184478bf2d28fcfcbbd4a`

- Passing tests: 614
- Failures: 0
- Errors: 0
- Skipped tests: 0
- Full analytical configurations: 1,130
- Verification report: Passed

### Limitations

- Ideal linear compute partitioning.
- Prescribed communication overlap.
- Simplified collective critical-path models.
- No actual NCCL or MPI execution.
- No physical GPU communication.
- No topology-specific network congestion.

---

## 11. E08 - RDMA and RoCEv2 Communication

### Objective

Evaluate modeled communication trade-offs between conventional copied TCP and simplified RDMA communication.

### Protocols

- TCP
- RDMA Read
- RDMA Write
- RDMA Send

### Experimental Components

1. Analytical protocol communication.
2. Ethernet and RoCEv2 packetization.
3. Cached and per-transfer memory registration.
4. Precision-aware KV-cache migration.
5. Shared-link contention simulation.
6. Matched statistical comparison.
7. Artifact verification.

### Experimental Coverage

| Metric | Pilot | Full |
|---|---:|---:|
| Protocol analytical configurations | 32 | 480 |
| Cache analytical configurations | 32 | 960 |
| Workload traces | 8 | 1,800 |
| TCP baseline executions | 8 | 1,800 |
| RDMA candidate executions | 24 | 10,800 |
| Matched comparisons | 24 | 10,800 |
| Matched request pairs | 960 | 2,160,000 |
| Total executions | 96 | 14,040 |
| Regression tests passed | 692 | 692 |
| Research figure files | 12 | 12 |

### Evidence Classification

| Category | Full Executions |
|---|---:|
| Protocol analytical | 480 |
| Cache analytical | 960 |
| TCP simulations | 1,800 |
| RDMA simulations | 10,800 |
| **Total** | **14,040** |

### Descriptive Statistical Results

Positive percentages favor RDMA.

| Metric | Pilot Mean | Full Mean |
|---|---:|---:|
| Analytical latency reduction | 20.33% | 29.60% |
| Mean response latency reduction | 17.16% | 18.91% |
| P50 latency reduction | 13.89% | 21.93% |
| P95 latency reduction | 13.65% | 15.23% |
| P99 latency reduction | 14.80% | 14.58% |
| CPU service reduction | 94.85% | 95.13% |
| Intermediate host-copy reduction | 100% | 100% |
| Payload throughput improvement | 0.79% | 0.64% |
| Completion time reduction | 0.78% | 0.63% |
| Mean queueing reduction | -2.78% | -3.83% |

Pooled values are arithmetic means of configuration-level percentage improvements.

Pilot and full configurations differ in scope.

### Protocol and Registration Results

| Protocol | Registration | Mean Latency Reduction | P95 Reduction | CPU Service Reduction |
|---|---|---:|---:|---:|
| Read | Cached | 21.20% | 16.75% | 96.34% |
| Read | Per transfer | 17.26% | 14.28% | 96.34% |
| Write | Cached | 20.23% | 15.76% | 96.34% |
| Write | Per transfer | 16.29% | 13.29% | 96.34% |
| Send | Cached | 21.22% | 16.90% | 92.69% |
| Send | Per transfer | 17.28% | 14.38% | 92.69% |

Cached registration improves pooled mean latency reduction by approximately 3.94 percentage points.

### Maximum Analytical Latency Reduction

Record: A00339

- Protocol: RDMA Write
- Bandwidth: 400 Gbps
- MTU: 9000 bytes
- Payload: 4096 bytes
- Registration: Cached
- Modeled latency reduction: 81.53%

### Maximum Simulated Mean Latency Reduction

Record: C09057

- Protocol: RDMA Write
- Bandwidth: 400 Gbps
- MTU: 9000 bytes
- Registration: Cached
- Precision: FP16
- Reference offered load: 0.5
- Distribution: Uniform
- Worker label: 1
- Seed: 46
- Request count: 200

| Metric | Result |
|---|---:|
| TCP mean response latency | 530.43 us |
| RDMA mean response latency | 159.69 us |
| Mean response latency reduction | 69.89% |
| P95 latency reduction | 65.19% |
| CPU service reduction | 96.25% |
| Throughput improvement | 0.93% |

### Outcome Distribution

| Metric | Improved | Regressed |
|---|---:|---:|
| Mean response latency | 9,745 | 1,055 |
| P50 response latency | 9,675 | 1,125 |
| P95 response latency | 9,170 | 1,630 |
| P99 response latency | 9,305 | 1,495 |
| CPU service demand | 10,800 | 0 |
| Payload throughput | 10,125 | 675 |
| Mean queueing latency | 2,870 | 7,930 |
| Analytical latency | 300 | 60 |

These are recorded descriptive outcome counts.

The analytical comparison count is 360.

### Negative Findings

- Worst analytical latency regression: 68.21%.
- Worst simulated mean latency regression: 7.38%.
- Mean queueing latency increased on average by 3.83%.
- Mean throughput improved by only 0.64%.

Large reductions in modeled CPU service demand do not imply equally large throughput improvements.

### Queueing Interpretation

Lower host preparation costs may make requests ready for network service earlier.

If the shared network is occupied, those requests can experience increased queueing while still achieving lower total response latency.

This is a plausible explanation consistent with the scheduler design, not an independently established causal mechanism.

### Execution Environment

| Parameter | Value |
|---|---|
| Execution date | December 14, 2026 |
| Python | 3.11.18 |
| Processor | AMD EPYC 7763 |
| Pilot regression duration | 6.104 seconds |
| Full regression duration | 5.959 seconds |
| Full internal manifest | 14,422 files |

Recorded source revision:

`a5d40adf1f79def2a626dec9a939b503322e387a`

### Validation

Both pilot and full verification reports passed.

| Metric | Result |
|---|---:|
| Passing tests | 692 |
| Failures | 0 |
| Errors | 0 |
| Skipped tests | 0 |
| Verified analytical records | 1,440 |
| Verified traces | 1,800 |
| Verified baselines | 1,800 |
| Verified comparisons | 10,800 |
| Verified request pairs | 2,160,000 |
| Research figure files | 12 |

### Independent Audit Scope

The prior artifact audit checked:

- Regression XML reports.
- Compressed archive SHA-256 fingerprints.
- Twenty individually accessible manifest entries per archive.
- Selected pooled statistics from the CSV records.
- Recorded source revision.
- Experimental verification reports.

The audit did not independently rehash every internal file or rerun every simulation.

### Scientific Limitations

- Illustrative timing coefficients.
- Simplified TCP and RDMA data paths.
- Conservative packet-header allowances.
- No physical RDMA NIC execution.
- No actual RDMA verbs.
- No GPUDirect RDMA.
- No complete RoCEv2 congestion control.
- No independent CPU-core scheduling.
- No physical distributed inference measurements.
- No statistical significance claims.

The modeled 100% intermediate host-copy reduction follows directly from protocol assumptions.

Worker counts are logical source labels and do not change aggregate arrival rates.

Removing the redundant worker-count dimension leaves 2,160 contention configurations including seeds.

TCP registration-mode variants are redundant controls.

Matched request pairs reuse baseline requests and are not independent observations.

---

## 12. Regression Test Summary

| Experiment | Passing Tests |
|---|---:|
| E06 | 564 |
| E07 | 614 |
| E08 | 692 |

The latest regression suite contains 692 passing test cases.

Stage 13 added 78 passing test cases relative to the Stage 12 baseline.

Cumulative successful pytest executions across the eight recorded full workflows: 2,194.

This is not a count of unique tests.

---

## 13. Reproducibility Standards

The research framework preserves:

- Configuration-controlled experiments.
- Deterministic random seeds.
- Matched workload traces.
- Explicit baseline definitions.
- Raw experimental records.
- Recorded environment metadata.
- Git source revisions.
- Machine-readable regression reports.
- Statistical analysis outputs.
- Research figures.
- SHA-256 artifact manifests.

Software verification establishes consistency with implemented assumptions.

It does not establish physical model accuracy.

---

## 14. Research Conclusion

FabricLLM AI demonstrates an integrated approach to studying LLM inference infrastructure, memory management, interconnect performance and communication scheduling.

The experimental findings highlight several trade-offs:

- Reduced-precision storage can decrease data movement.
- Memory and communication costs depend on workload configuration.
- First-token latency improvements can coexist with severe decode bottlenecks.
- Collective algorithm selection depends on payload size and startup costs.
- Memory registration can offset modeled RDMA advantages.
- Lower endpoint CPU service demand does not necessarily produce proportional throughput gains.
- Shared-resource contention can introduce latency regressions.

Future experiments will investigate infrastructure processor offloading, adaptive scheduling and secure multi-tenant inference.

All conclusions remain conditional on the documented experimental assumptions and limitations.
