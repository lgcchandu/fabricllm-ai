# FabricLLM AI

### LLM Inference, Memory Architecture and AI Systems Research

FabricLLM AI is an independent research framework investigating
the performance, memory efficiency and scalability of large
language model inference systems.

The project combines measured CPU-based inference benchmarks,
native C++ memory characterization, heterogeneous memory
simulation, analytical interconnect models and discrete-event
fabric scheduling to study the cost of KV-cache data movement
and resource contention in AI infrastructure.

**Researcher:** Lohit Chandu Golli  
**Research status:** Active independent research  
**License:** MIT

---
## Research Documentation

- [Experimental Research Results](research/EXPERIMENTAL_RESULTS.md)
  — Methodology, quantitative findings, experimental coverage,
  reproducibility and research limitations.

## Research Overview

Modern LLM inference systems face increasing challenges related
to memory capacity, memory bandwidth, KV-cache management,
interconnect contention and efficient resource utilization.

FabricLLM AI investigates these challenges through reproducible
experiments spanning:

- Transformer inference and runtime profiling
- Reduced-precision KV-cache migration
- Native C++ memory performance characterization
- Heterogeneous memory hierarchy simulation
- PCIe and CXL interconnect modeling
- Discrete-event fabric scheduling
- Resource contention and worker fairness

Future research will extend the framework toward disaggregated
prefill/decode execution, distributed communication, hardware
offload modeling and secure multi-tenant inference.

## Research Questions

1. How does prompt length affect inference latency and
   KV-cache memory consumption?

2. How does reduced-precision KV-cache storage influence
   serialization overhead and migration latency?

3. How do working-set size, access patterns and thread
   parallelism influence memory performance?

4. How do heterogeneous memory placement and eviction
   policies affect modeled inference memory costs?

5. How do interconnect bandwidth, payload size and scheduling
   policies influence transfer latency and fabric contention?

6. What trade-offs exist between average latency, tail latency,
   throughput and worker fairness?

## Research Architecture

```mermaid
flowchart TD
    A[Synthetic LLM Workloads] --> B[Transformer Inference]
    B --> C[Runtime Profiling]
    B --> D[KV-Cache Management]
    D --> E[Reduced-Precision Migration]
    D --> F[Heterogeneous Memory Simulator]
    G[Native C++ Memory Benchmarks] --> H[Memory Characterization]
    F --> I[PCIe and CXL Models]
    E --> I
    I --> J[Discrete-Event Fabric Scheduler]
    J --> K[Latency Throughput and Fairness Analysis]
    C --> L[Research Evaluation]
    H --> L
    K --> L
```

## Experimental Evidence

The following totals include completed full experiments only.
Pilot experiments and warmup runs are excluded.

| Experiment | Research Area | Evidence Type | Runs |
|---|---|---|---:|
| E01 | LLM inference profiling | Measured | 45 |
| E02 | KV-cache migration | Measured | 90 |
| E03 | Native memory benchmarking | Measured | 400 |
| E04 | Heterogeneous memory hierarchy | Simulated | 360 |
| E05-A | PCIe characterization | Analytical | 324 |
| E05-B | Fabric scheduling | Simulated | 360 |
| E05-C | CXL memory sensitivity | Analytical | 90 |
| **Total** | | | **1,669** |

### Evidence Classification

| Category | Completed Runs |
|---|---:|
| Measured software benchmarks | 535 |
| Discrete-event simulations | 720 |
| Analytical model configurations | 414 |
| **Total** | **1,669** |

The simulation experiments evaluated:

- 720,000 synthetic memory access requests
- 72,000 synthetic fabric transfer requests

These are modeled workload events, not physical hardware
transactions.

## Key Research Findings

| Finding | Result | Evidence Type |
|---|---:|---|
| Serialized KV-cache payload reduction | Up to 49.99% | Measured |
| Local KV-cache round-trip latency reduction | Up to 37.47% | Measured |
| Native memory bandwidth scaling | Up to 2.36x | Measured |
| Heterogeneous memory service cost reduction | Up to 70.37% | Simulated |
| Fabric mean response latency reduction | Up to 94.92% | Simulated |
| Fabric queueing delay reduction | 96.64% in selected configuration | Simulated |

Reported improvements are configuration-specific results,
not universal performance guarantees.

## E01 - LLM Inference Profiling

Implemented an explicit transformer inference pipeline using
Python, PyTorch and Hugging Face Transformers.

### Model

- Qwen2.5-Coder-0.5B-Instruct
- 494,032,768 parameters
- 24 transformer layers
- 14 attention heads
- 2 key-value attention heads
- CPU-based FP32 execution

### Evaluation

- Prompt lengths from 32 to 512 tokens
- Output lengths of 8, 16 and 32 tokens
- 15 experimental configurations
- 45 measured runs

Metrics include:

- Prefill latency
- Time to first token
- Time per output token
- Generation throughput
- Process memory consumption
- KV-cache storage requirements

## E02 - KV-Cache Migration

Implemented local in-memory KV-cache serialization,
reduced-precision conversion, integrity verification,
deserialization and cache restoration.

The evaluation compares FP32 and FP16 storage across
multiple prompt lengths and batch sizes.

### Results

- 90 measured runs
- 30 experimental configurations
- Up to 49.99% smaller serialized payloads
- Up to 37.47% lower median local round-trip latency
- Exact generated-output agreement in all 45 FP16 trials

FP16 cache data was restored to FP32 before continuation
decoding.

These results characterize local software serialization
and restoration overhead, not physical network transfer
performance or general model-quality preservation.

## E03 - Native Memory Characterization

Developed a C++17 memory benchmarking framework using
CMake and multithreaded execution.

### Workloads

- Sequential memory reads
- Sequential memory writes
- Memory copying
- Dependent pointer-chasing

### Evaluation

- Working-set sizes from 16 KiB to 128 MiB
- One, two and four-thread configurations
- 80 experimental configurations
- 400 measured runs

The maximum observed median bandwidth scaling was 2.36x
for a four-thread sequential read workload relative to
its single-thread baseline at a 1 MiB working-set size.

The experiments measure effective application-level memory
performance on virtualized CPU runners, not physical
memory bus bandwidth.

## E04 - Heterogeneous Memory Hierarchy

Implemented a configurable four-tier memory simulator
representing:

- SRAM
- High-bandwidth memory
- Host DRAM
- CXL-attached memory

The simulator evaluates FIFO, LRU and LFU placement and
eviction policies under varying memory pressure and
synthetic access distributions.

### Evaluation

- 360 simulations
- 720,000 synthetic access requests
- Uniform, Zipf and bursty workloads
- Five random seeds
- FP32 and FP16 storage

Reduced-precision storage achieved up to 70.37% lower
modeled total service cost across matched configurations.

The memory hierarchy parameters are analytical assumptions
rather than measurements from physical heterogeneous
memory hardware.

## E05 - Interconnect and Fabric Performance

Implemented configurable PCIe bandwidth models,
CXL Type 3 memory access models and a discrete-event
shared-fabric scheduler.

### Analytical Evaluation

- PCIe Gen 3, Gen 4 and Gen 5
- x4, x8 and x16 lane configurations
- Configurable payload efficiency
- Endpoint bandwidth constraints
- CXL memory access latency and bandwidth sensitivity

### Scheduling Evaluation

- FIFO
- Shortest Job First
- Round Robin
- One, four, eight and sixteen workers
- Multiple offered-load conditions
- Five random seeds
- Matched FP32 and FP16 workload traces

### Results

- 324 PCIe analytical configurations
- 90 CXL analytical configurations
- 360 scheduling simulations
- 72,000 simulated transfer requests

At 120% nominal FP32 offered load with 16 workers,
the FIFO configuration achieved:

| Metric | FP32 | FP16 |
|---|---:|---:|
| Median mean response latency | 5.5661 ms | 0.2830 ms |
| Median mean queueing delay | 5.3346 ms | 0.1791 ms |

This represents a 94.92% reduction in modeled mean
response latency and a 96.64% reduction in modeled
mean queueing delay for this configuration.

The results illustrate how reduced payload sizes can
alleviate queueing pressure in a modeled shared fabric.

Scheduling experiments also investigate:

- P50, P95 and P99 latency
- Effective payload throughput
- Fabric utilization
- Normalized slowdown
- Jain's worker fairness index
- Queue depth

## Reproducibility

The project uses automated GitHub Actions workflows,
configuration-controlled experiments, recorded environment
metadata and regression testing.

Full experiment reports contain:

- Experiment configurations
- Runtime environment information
- Raw experimental records
- Statistical summaries
- Git commit identifiers
- Regression test reports

The five full experiment test reports contain 324
successful pytest test executions with zero reported
failures, errors or skipped tests.

This total represents cumulative test executions across
the experiment workflows, not necessarily unique tests.

### Available Workflows

| Workflow | Purpose |
|---|---|
| research-inference-profiling.yml | Transformer inference profiling |
| research-cache-migration.yml | KV-cache migration evaluation |
| research-native-memory.yml | Native C++ memory benchmarking |
| research-memory-hierarchy.yml | Heterogeneous memory simulation |
| research-interconnect.yml | PCIe, CXL and fabric scheduling |

The workflows support pilot and full experiment modes.

See the repository Actions tab for experiment execution
and available workflow artifacts.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python, C++17 |
| Machine learning | PyTorch, Hugging Face Transformers |
| Systems | Linux, multithreading |
| Build automation | CMake |
| Performance research | Runtime profiling, memory benchmarking |
| Simulation | Discrete-event simulation |
| Testing | pytest, CTest |
| Automation | GitHub Actions |
| Version control | Git |

## Research Limitations

- The inference benchmarks use a CPU-based 494M-parameter
  transformer rather than a production GPU cluster.
- Workloads are synthetic and do not represent production
  serving traffic.
- Local KV-cache migration does not measure physical
  network transport.
- PCIe and CXL results are analytical estimates.
- Heterogeneous memory and fabric scheduling results
  are simulations.
- Fabric worker count represents request ownership and
  does not independently increase aggregate offered load.
- Simulated FP16 transfers exclude conversion overhead
  and potential model-quality degradation.
- Reported improvements are descriptive and
  configuration-specific.
- No physical CXL, RDMA, IPU or DPU hardware validation
  has been performed.

## Research Roadmap

### Implemented

- [x] Transformer inference engine
- [x] Runtime performance profiling
- [x] KV-cache migration
- [x] Native C++ memory benchmarks
- [x] Heterogeneous memory simulation
- [x] PCIe and CXL analytical models
- [x] Discrete-event fabric scheduling
- [x] Automated experimental workflows

### Planned

- [ ] Disaggregated prefill and decode architecture
- [ ] Distributed inference communication
- [ ] RDMA and RoCE communication modeling
- [ ] IPU/DPU offload simulation
- [ ] Adaptive fabric scheduling
- [ ] Multi-tenant KV-cache isolation
- [ ] Agentic AI infrastructure security
- [ ] Integrated inference evaluation
- [ ] Independent technical research report

## Research Interests

- AI systems and inference infrastructure
- Computer architecture
- Memory systems and heterogeneous computing
- Distributed systems
- High-performance data movement
- Resource-efficient machine learning
- Secure AI infrastructure

## Author

**Lohit Chandu Golli**

PhD Student - Technology and Artificial Intelligence  
M.S. in Computer Science

GitHub: https://github.com/lgcchandu

## License

MIT License.

## Research Disclaimer

FabricLLM AI is an independent research project under
active development. It is not affiliated with Intel,
Keysight, or any other commercial hardware vendor.

The research has not undergone academic peer review.
Measured, simulated and analytical results are explicitly
distinguished throughout the project.
