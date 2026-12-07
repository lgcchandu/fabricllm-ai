# FabricLLM AI — Experimental Research Results

**Author:** Lohit Chandu Golli
**Date:** December 2026
**Status:** Interim independent research report
**Repository:** https://github.com/lgcchandu/fabricllm-ai

---

## Abstract

Large language model inference introduces significant memory
capacity, bandwidth and data movement challenges.

This research investigates transformer inference performance,
reduced-precision KV-cache migration, native memory behavior,
heterogeneous memory placement and interconnect contention.

The framework combines 535 measured software benchmarks,
720 discrete-event simulations and 414 analytical model
configurations across five experimental studies.

Results demonstrate configuration-specific improvements in
serialized cache size, local migration latency, native memory
bandwidth and modeled memory and interconnect service costs.

The research establishes a foundation for subsequent
investigation of disaggregated inference, distributed
communication and hardware-assisted data movement.

## 1. Research Objectives

- Characterize transformer inference latency and memory usage.
- Evaluate reduced-precision KV-cache migration.
- Investigate memory performance across working-set sizes.
- Compare heterogeneous memory placement policies.
- Model PCIe and CXL data movement costs.
- Evaluate fabric scheduling under varying offered loads.
- Identify latency, throughput and fairness trade-offs.

## 2. Experimental Methodology

Experiments are classified into three evidence categories:

### Measured

Actual software execution on CPU-based environments,
including transformer inference, cache serialization
and native C++ memory operations.

### Simulated

Discrete-event experiments using synthetic workloads
and configurable memory and fabric parameters.

### Analytical

Mathematical estimates of bandwidth, serialization
latency and memory access costs.

Pilot experiments and warmup runs are excluded from
the full experiment totals.

## 3. Experimental Coverage

| ID | Experiment | Evidence | Runs |
|---|---|---|---:|
| E01 | Inference profiling | Measured | 45 |
| E02 | KV-cache migration | Measured | 90 |
| E03 | Native memory characterization | Measured | 400 |
| E04 | Memory hierarchy | Simulated | 360 |
| E05-A | PCIe characterization | Analytical | 324 |
| E05-B | Fabric scheduling | Simulated | 360 |
| E05-C | CXL sensitivity | Analytical | 90 |
| Total | | | 1669 |

## 4. E01 — Transformer Inference Profiling

### Model Configuration

- Model: Qwen2.5-Coder-0.5B-Instruct
- Parameters: 494,032,768
- Transformer layers: 24
- Attention heads: 14
- KV heads: 2
- Head dimension: 64
- Execution: CPU, FP32

### Evaluation Metrics

- Prefill latency
- Time to first token
- Time per output token
- Generation throughput
- Process memory consumption
- Logical KV-cache size

### KV-Cache Storage Model

For a transformer using grouped-query attention:

KV bytes = 2 × layers × batch size × sequence length
           × KV heads × head dimension × bytes per element

For the evaluated model, FP32 KV-cache storage requires
24 KiB per sequence token per batch element.

### Interpretation

Increasing sequence length increases KV-cache storage
requirements and changes inference execution costs.

The measurements establish a CPU-based reference for
subsequent cache migration and memory experiments.

## 5. E02 — Reduced-Precision KV-Cache Migration

### Methodology

The migration pipeline performs:

1. KV-cache extraction.
2. Optional FP16 conversion.
3. In-memory serialization.
4. SHA-256 integrity verification.
5. Deserialization.
6. Restoration to FP32.
7. Continuation decoding.

The full evaluation includes 90 measured runs across
prompt lengths, batch sizes and storage precision.

### Selected Results

| Metric | Result |
|---|---:|
| Maximum serialized payload reduction | 49.99% |
| Maximum median local round-trip latency reduction | 37.47% |

### Interpretation

Reduced-precision storage decreases the amount of data
that must be serialized and restored.

The experiment measures local software operations,
not transport over a physical network.

Output agreement on the evaluated synthetic prompts
does not establish general model-quality equivalence.

## 6. E03 — Native C++ Memory Characterization

### Implementation

A C++17 benchmarking framework evaluates:

- Sequential memory reads
- Sequential memory writes
- Memory copying
- Dependent pointer-chasing

The full experiment includes 400 measured runs
across 80 configurations.

Working-set sizes range from 16 KiB to 128 MiB.

### Selected Sequential Read Results

Median effective bandwidth in GiB/s:

| Working Set | 1 Thread | 2 Threads | 4 Threads |
|---|---:|---:|---:|
| 16 KiB | 102.29 | 114.11 | 199.96 |
| 256 KiB | 106.33 | 112.16 | 203.81 |
| 1 MiB | 86.00 | 115.74 | 202.67 |
| 4 MiB | 77.34 | 118.19 | 154.81 |
| 24 MiB | 69.56 | 117.05 | 153.41 |
| 48 MiB | 38.62 | 48.41 | 69.51 |
| 128 MiB | 32.19 | 36.27 | 40.17 |

### Selected Pointer-Chasing Results

| Working Set | Median Latency |
|---|---:|
| 16 KiB | 1.37 ns |
| 256 KiB | 3.84 ns |
| 1 MiB | 7.30 ns |
| 4 MiB | 14.62 ns |
| 24 MiB | 28.05 ns |
| 48 MiB | 115.03 ns |
| 128 MiB | 132.59 ns |

### Findings

- Maximum observed median read bandwidth scaling: 2.36x.
- Larger working sets exhibit substantially higher
  dependent memory access latency.
- Thread scaling varies with working-set size and operation.

The benchmark measures effective application-level
bandwidth on a virtualized CPU environment.

Cache residency, thread affinity and physical memory
bus utilization are not independently controlled.

## 7. E04 — Heterogeneous Memory Hierarchy

### Architecture

The simulator represents four configurable memory tiers:

| Tier | Capacity | Assumed Bandwidth | Assumed Latency |
|---|---:|---:|---:|
| SRAM | 8 MiB | 1000 GiB/s | 5 ns |
| HBM | 128 MiB | 500 GiB/s | 100 ns |
| Host DRAM | 512 MiB | 40 GiB/s | 130 ns |
| CXL memory | 2 GiB | 25 GiB/s | 300 ns |

These parameters are modeling assumptions,
not physical hardware measurements.

### Experimental Design

- Placement and eviction policies: FIFO, LRU, LFU
- Storage precision: FP32, FP16
- Memory pressure: 0.5x, 1.0x, 1.5x, 2.0x
- Access distributions: Uniform, Zipf, Bursty
- Random seeds: 42–46
- Requests per simulation: 2000

Total: 360 simulations and 720,000 synthetic accesses.

### Selected Results

At 2.0x reference memory pressure, the median modeled
total service costs across five seeds were:

| Workload | Policy | FP32 (ms) | FP16 (ms) |
|---|---|---:|---:|
| Uniform | FIFO | 2932.21 | 871.46 |
| Uniform | LRU | 2924.74 | 879.93 |
| Uniform | LFU | 2951.51 | 874.43 |
| Zipf | FIFO | 1802.42 | 849.59 |
| Zipf | LRU | 1409.81 | 526.25 |
| Zipf | LFU | 1110.89 | 473.12 |
| Bursty | FIFO | 2048.29 | 795.14 |
| Bursty | LRU | 1997.37 | 786.13 |
| Bursty | LFU | 2196.39 | 804.24 |

### Findings

- Maximum modeled service cost reduction: 70.37%.
- Aggregate migration volume reduction: 65.77%.
- FP32 aggregate terminal evictions: 33,914.
- FP16 aggregate terminal evictions: 19.

The maximum service cost improvement occurred with
LFU under the uniform workload at 2.0x reference
memory pressure.

LFU performed well under skewed access distributions,
while LRU performed well under bursty workloads in
selected configurations.

No universal best placement policy is established.

## 8. E05 — PCIe, CXL and Fabric Scheduling

### E05-A — PCIe Analytical Model

The model represents:

- PCIe generations 3, 4 and 5.
- Lane widths x4, x8 and x16.
- 128b/130b encoding efficiency.
- Configurable payload efficiency.
- Endpoint bandwidth constraints.
- Fixed transfer setup latency.

The full experiment evaluates 324 configurations.

Effective bandwidth is determined by the minimum
applicable link and endpoint bandwidth.

Transfer latency is modeled as:

Total latency = fixed latency + payload / effective bandwidth

### E05-B — Discrete-Event Fabric Scheduling

The simulator evaluates:

- FIFO scheduling
- Shortest Job First scheduling
- Round Robin scheduling
- 1, 4, 8 and 16 workers
- Nominal offered loads of 0.5, 0.9 and 1.2
- FP32 and FP16 payloads
- Five random seeds

Total: 360 simulations and 72,000 transfer requests.

Matched precision experiments preserve the logical
workload and arrival trace while changing payload size.

### Selected High-Load Results

Configuration:

- PCIe Gen 5 x16 reference fabric
- 16 workers
- 120% nominal FP32 offered load
- FIFO scheduling

| Metric | FP32 | FP16 |
|---|---:|---:|
| Median mean response latency | 5.5661 ms | 0.2830 ms |
| Median mean queueing delay | 5.3346 ms | 0.1791 ms |

The selected configuration demonstrates:

- 94.92% lower modeled mean response latency.
- 96.64% lower modeled mean queueing delay.
- 50% smaller logical transfer payloads.

These results are specific to the simulated workload,
reference bandwidth and scheduling assumptions.

### Scheduling Metrics

- Mean response latency
- P50, P95 and P99 response latency
- Queueing latency
- Effective payload throughput
- Link utilization
- Normalized slowdown
- Jain's worker fairness index

### E05-C — CXL Memory Sensitivity

The analytical CXL Type 3 model evaluates:

- Fabric lane width
- Device memory bandwidth
- Protocol efficiency
- Access size
- Fixed controller and memory latency

The full experiment includes 90 analytical configurations.

The model illustrates the relative influence of fixed
latency and bandwidth on small and large memory accesses.

It does not implement a protocol-accurate CXL device.

## 9. Experimental Reproducibility

The research uses:

- Git-based version control.
- Configuration-controlled experimental matrices.
- Deterministic synthetic workload generation.
- Multiple random seeds for simulation experiments.
- Recorded execution environment metadata.
- Regression and integration tests.
- Machine-readable experimental records.
- Automated GitHub Actions workflows.

### Reported Test Executions

| Experiment | Passed |
|---|---:|
| E01 | 92 |
| E02 | 111 |
| E03 | 26 |
| E04 | 38 |
| E05 | 57 |
| Total | 324 |

These are cumulative pytest executions across the
full experiment reports, not necessarily unique tests.

## 10. Threats to Validity

### Hardware Representativeness

Measured experiments use CPU-based environments.
Results do not establish GPU cluster or physical
accelerator performance.

### Workload Representativeness

Synthetic prompts, memory access distributions and
transfer traces do not capture all characteristics
of production inference workloads.

### Modeling Assumptions

Memory and interconnect bandwidth, latency and
protocol efficiency are configurable assumptions.

### Precision Effects

Simulated FP16 experiments exclude conversion overhead
and potential downstream model-quality degradation.

### Statistical Interpretation

Reported improvements are descriptive and specific
to evaluated configurations.

Multiple seeds characterize variability but do not
independently establish statistical significance.

### Concurrency

Fabric worker count represents request ownership,
not independently increasing aggregate offered load.

## 11. Future Research

- Disaggregated prefill and decode execution.
- Distributed inference communication.
- RDMA and RoCE communication modeling.
- IPU and DPU-assisted data movement.
- Adaptive KV-cache placement.
- Multi-tenant cache isolation.
- Secure agentic inference infrastructure.
- Integrated end-to-end inference evaluation.

These directions are planned and are not represented
as completed research contributions.

## 12. Conclusion

FabricLLM AI provides a reproducible framework for
investigating LLM inference, memory behavior and
interconnect performance.

The completed experiments demonstrate how payload
precision, memory pressure, access locality and
fabric scheduling influence measured or modeled
performance under controlled conditions.

The framework establishes a foundation for continued
research into scalable and resource-efficient
AI inference infrastructure.

## Research Disclosure

This is an interim independent technical report.

It has not undergone academic peer review.

The project is not affiliated with Intel or any
commercial hardware vendor.

No physical CXL, RDMA, IPU or DPU hardware validation
has been performed.
