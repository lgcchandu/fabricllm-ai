# FabricLLM AI

### LLM Inference, Memory Architecture and AI Systems Research

FabricLLM AI is an independent research framework investigating the performance, memory efficiency and scalability of large language model inference systems.

The project combines measured CPU-based inference benchmarks, native C++ memory characterization, heterogeneous memory simulation, analytical interconnect models, discrete-event fabric scheduling, disaggregated inference simulation and distributed communication modeling.

**Researcher:** Lohit Chandu Golli  
**Research status:** Active independent research  
**Development progress:** Stage 13 of 26  
**License:** MIT

---

## Research Documentation

- [Experimental Research Results](research/EXPERIMENTAL_RESULTS.md)
- [E08 RDMA and RoCEv2 Communication](research/E08_RDMA_COMMUNICATION.md)

## Research Overview

Modern LLM inference systems face increasing challenges related to memory capacity, memory bandwidth, KV-cache management, interconnect contention and efficient resource utilization.

FabricLLM AI investigates these challenges through reproducible experiments spanning:

- Transformer inference and runtime profiling
- Reduced-precision KV-cache migration
- Native C++ memory performance characterization
- Heterogeneous memory hierarchy simulation
- PCIe and CXL interconnect modeling
- Discrete-event fabric scheduling
- Resource contention and worker fairness
- Disaggregated prefill and decode inference
- SLO attainment and inference goodput
- Distributed collective communication
- RDMA and RoCEv2 communication modeling

Future research will extend the framework toward infrastructure processor offloading, adaptive scheduling and secure multi-tenant inference.

## Research Questions

1. How does prompt length affect inference latency and KV-cache memory consumption?
2. How does reduced-precision KV-cache storage influence serialization overhead and migration latency?
3. How do working-set size, access patterns and thread parallelism influence memory performance?
4. How do heterogeneous memory placement and eviction policies affect modeled inference memory costs?
5. How do interconnect bandwidth, payload size and scheduling policies influence transfer latency and fabric contention?
6. What trade-offs exist between average latency, tail latency, throughput and worker fairness?
7. How do static prefill/decode allocations affect first-token latency, generation latency, throughput and goodput?
8. How do collective communication algorithms influence distributed inference scalability?
9. How do memory registration, packetization and protocol assumptions affect modeled RDMA communication performance?
10. How does reduced-precision KV-cache migration affect network contention?

---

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
    A --> M[Matched Inference Workloads]
    M --> N[Colocated Baseline]
    M --> O[Disaggregated Prefill and Decode]
    I --> O
    N --> P[Latency SLO and Goodput Comparison]
    O --> P
    P --> L
    D --> Q[Distributed Collective Communication]
    D --> R[RDMA and RoCEv2 Models]
    R --> S[Network Contention Simulation]
    Q --> L
    S --> L
    L --> T[Statistical Analysis]
    T --> U[Experimental Verification]
    U --> V[Research Artifacts]
```

---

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
| E06 | Disaggregated inference | Simulated | 1,080 |
| E07 | Distributed communication | Analytical | 1,130 |
| E08 | RDMA and RoCEv2 communication | Analytical / simulated | 14,040 |
| **Total** | | | **17,919** |

### Evidence Classification

| Category | Completed Runs |
|---|---:|
| Measured software benchmarks | 535 |
| Discrete-event simulations | 14,400 |
| Analytical model configurations | 2,984 |
| **Total** | **17,919** |

The simulation experiments evaluated:

- 720,000 synthetic memory access requests
- 72,000 synthetic fabric transfer requests
- 162,000 matched inference request pairs across 810 comparisons
- 2,160,000 matched network request pairs across 10,800 comparisons

E06 includes 270 colocated and 810 disaggregated engine executions.

E08 includes 1,800 TCP baseline executions and 10,800 RDMA candidate executions.

Matched pairs reuse baseline requests and are not independent observations.

These counts represent experimental executions and modeled workload events, not physical hardware transactions.

---

## Key Research Findings

| Finding | Result | Evidence Type |
|---|---:|---|
| Serialized KV-cache payload reduction | Up to 49.99% | Measured |
| Local KV-cache round-trip latency reduction | Up to 37.47% | Measured |
| Native memory bandwidth scaling | Up to 2.36x | Measured |
| Heterogeneous memory service cost reduction | Up to 70.37% | Simulated |
| Fabric mean response latency reduction | Up to 94.92% | Simulated |
| Fabric queueing delay reduction | 96.64% in selected configuration | Simulated |
| Mean TTFT improvement across E06 comparisons | 40.70% | Simulated |
| Maximum mean TTFT improvement | 97.38% | Simulated |
| FP16 cache handoff latency reduction | 49.80% | Simulated |
| Maximum RDMA communication latency reduction | 81.53% | Analytical |
| Maximum RDMA mean response latency reduction | 69.89% | Simulated |
| Average RDMA mean response latency reduction | 18.91% | Simulated |
| Average RDMA P95 latency reduction | 15.23% | Simulated |
| Average RDMA CPU service reduction | 95.13% | Simulated |

Reported improvements are configuration-specific results, not universal performance guarantees.

Negative findings and research limitations are documented alongside positive results.

---

## E01 - LLM Inference Profiling

Implemented an explicit transformer inference pipeline using Python, PyTorch and Hugging Face Transformers.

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

### Metrics

- Prefill latency
- Time to first token
- Time per output token
- Generation throughput
- Process memory consumption
- KV-cache storage requirements

---

## E02 - KV-Cache Migration

Implemented local in-memory KV-cache serialization, reduced-precision conversion, integrity verification, deserialization and cache restoration.

The evaluation compares FP32 and FP16 storage across multiple prompt lengths and batch sizes.

### Results

- 90 measured runs
- 30 experimental configurations
- Up to 49.99% smaller serialized payloads
- Up to 37.47% lower median local round-trip latency
- Exact generated-output agreement in all 45 FP16 trials

FP16 cache data was restored to FP32 before continuation decoding.

These results characterize local software serialization and restoration overhead, not physical network transfer performance or general model-quality preservation.

---

## E03 - Native Memory Characterization

Developed a C++17 memory benchmarking framework using CMake and multithreaded execution.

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

The maximum observed median bandwidth scaling was 2.36x for a four-thread sequential read workload relative to its single-thread baseline at a 1 MiB working-set size.

The experiments measure effective application-level memory performance on virtualized CPU runners, not physical memory bus bandwidth.

---

## E04 - Heterogeneous Memory Hierarchy

Implemented a configurable four-tier memory simulator representing:

- SRAM
- High-bandwidth memory
- Host DRAM
- CXL-attached memory

The simulator evaluates FIFO, LRU and LFU placement and eviction policies under varying memory pressure and synthetic access distributions.

### Evaluation

- 360 simulations
- 720,000 synthetic access requests
- Uniform, Zipf and bursty workloads
- Five random seeds
- FP32 and FP16 storage

Reduced-precision storage achieved up to 70.37% lower modeled total service cost across matched configurations.

The memory hierarchy parameters are analytical assumptions rather than measurements from physical heterogeneous memory hardware.

---

## E05 - Interconnect and Fabric Performance

Implemented configurable PCIe bandwidth models, CXL Type 3 memory access models and a discrete-event shared-fabric scheduler.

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

At 120% nominal FP32 offered load with 16 workers, the selected FIFO configuration achieved:

- 94.92% lower median mean response latency
- 96.64% lower median mean queueing delay

These results describe modeled fabric behavior under selected configurations.

They do not represent physical PCIe or CXL hardware measurements.

---

## E06 - Disaggregated LLM Inference

Implemented a matched comparison between colocated inference and disaggregated prefill/decode architectures.

### Architecture

```mermaid
flowchart LR
    A[Matched Workload] --> B[Colocated Engine]
    A --> C[Prefill Workers]
    C --> D[KV-Cache Transfer]
    D --> E[Decode Workers]
    B --> F[Evaluation]
    E --> F
    F --> G[Latency Throughput and Goodput]
```

### Experimental Coverage

| Metric | Full Experiment |
|---|---:|
| Workload traces | 135 |
| Colocated executions | 270 |
| Disaggregated executions | 810 |
| Matched comparisons | 810 |
| Matched request pairs | 162,000 |
| Total executions | 1,080 |
| Passing regression tests | 564 |
| Research figure files | 10 |

### Experimental Factors

- Worker counts: 4, 8 and 16
- Prefill allocation: 25%, 50% and 75%
- Precision: FP32 and FP16
- Offered load: 0.5, 0.9 and 1.2
- Uniform, mixed and bursty workloads
- Seeds 42 through 46
- 200 requests per workload trace

### Results

Positive percentages favor the disaggregated candidate.

| Prefill Allocation | Mean TTFT Improvement | P95 TTFT Improvement | Throughput Improvement |
|---|---:|---:|---:|
| 25% | 9.75% | 13.49% | -3.60% |
| 50% | 55.42% | 55.06% | -20.10% |
| 75% | 56.92% | 55.88% | -54.37% |

Across all 810 comparisons:

- Mean TTFT improvement: 40.70%
- Maximum mean TTFT improvement: 97.38%
- Mean TTFT improved in 668 comparisons
- Mean TTFT regressed in 114 comparisons
- Mean TTFT tied in 28 comparisons
- FP16 reduced mean modeled cache handoff latency by 49.80%

### Negative Findings

All 810 comparisons recorded regressions in mean TPOT, P95 end-to-end latency and modeled standard goodput.

Throughput improved in only two comparisons.

The results demonstrate that improving first-token latency does not necessarily improve overall serving performance.

Static worker allocation can create decode-stage bottlenecks.

The model excludes continuous batching, token-level preemption and KV-cache capacity constraints.

Timing coefficients and SLO targets are illustrative rather than production-calibrated.

---

## E07 - Distributed Inference Communication

Implemented analytical collective communication and distributed inference scaling models.

### Supported Communication Operations

- Point-to-point communication
- Ring all-reduce
- Tree all-reduce
- Ring all-gather
- Ring reduce-scatter

### Experimental Coverage

| Metric | Pilot | Full |
|---|---:|---:|
| Collective configurations | 36 | 630 |
| Inference configurations | 32 | 500 |
| Total configurations | 68 | 1,130 |
| Passing regression tests | 614 | 614 |
| Research figure files | 8 | 8 |

### Experimental Factors

- Workers: 2, 4, 8, 16 and 32
- Network bandwidth: 25, 50, 100, 200 and 400 Gbps
- Payload sizes: 4 KiB to 256 MiB
- FP32 and FP16 communication
- Compute/communication overlap from 0 to 100%

### Findings

The experiment evaluated communication startup costs, serialization overhead, collective algorithm selection and exposed communication latency.

Across 150 matched ring/tree all-reduce configurations, the recorded results favor ring in 120 configurations and tree in 30 configurations.

Tree algorithms can benefit small-message communication through fewer startup stages.

Ring algorithms can benefit larger transfers through lower modeled critical-path data movement.

The inference model assumes ideal compute partitioning and prescribed communication overlap.

The experiment does not establish physical distributed GPU scaling or measured collective performance.

### Reproducibility

Recorded source revision:

`6f6e8e31d7cda97446c184478bf2d28fcfcbbd4a`

Both experimental verification reports passed.

The full workflow recorded 614 passing regression tests with zero failures, errors or skips.

---

## E08 - RDMA and RoCEv2 Communication Modeling

Implemented analytical and simulated communication models comparing conventional copied TCP against simplified RDMA Read, RDMA Write and RDMA Send.

### Research Components

- Protocol-specific communication costs
- Ethernet and RoCEv2 packetization
- Standard and jumbo MTU configurations
- Cached and per-transfer memory registration
- Intermediate host-copy modeling
- Endpoint CPU service modeling
- Precision-aware KV-cache migration
- Readiness-ordered FIFO network scheduling
- Matched contention simulations
- Descriptive statistical analysis
- Independent software verification

### Architecture

```mermaid
flowchart TD
    A[KV-Cache Payload] --> B[TCP]
    A --> C[RDMA Read]
    A --> D[RDMA Write]
    A --> E[RDMA Send]
    B --> F[Packetization]
    C --> F
    D --> F
    E --> F
    F --> G[Analytical Transfer Costs]
    G --> H[Network Contention Simulator]
    H --> I[Matched Baseline Comparison]
    I --> J[Statistical Analysis]
    J --> K[Artifact Verification]
```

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
| Passing regression tests | 692 | 692 |
| Failures | 0 | 0 |
| Errors | 0 | 0 |
| Skipped tests | 0 | 0 |
| Research figure files | 12 | 12 |

### Experimental Results

Positive percentages favor the RDMA candidate.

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

These are arithmetic means of configuration-level percentages.

Pilot and full matrices differ in scope and are not directly matched.

### Protocol Comparison

| Protocol | Registration | Mean Latency Reduction | P95 Reduction | CPU Service Reduction |
|---|---|---:|---:|---:|
| RDMA Read | Cached | 21.20% | 16.75% | 96.34% |
| RDMA Read | Per transfer | 17.26% | 14.28% | 96.34% |
| RDMA Write | Cached | 20.23% | 15.76% | 96.34% |
| RDMA Write | Per transfer | 16.29% | 13.29% | 96.34% |
| RDMA Send | Cached | 21.22% | 16.90% | 92.69% |
| RDMA Send | Per transfer | 17.28% | 14.38% | 92.69% |

Cached registration improved pooled mean latency reduction by approximately 3.94 percentage points across all three protocols.

### Maximum Analytical Improvement

- Record: A00339
- Protocol: RDMA Write
- Bandwidth: 400 Gbps
- MTU: 9000 bytes
- Payload: 4096 bytes
- Registration: Cached
- Analytical latency reduction: 81.53%

### Maximum Simulated Improvement

- Record: C09057
- Protocol: RDMA Write
- Bandwidth: 400 Gbps
- MTU: 9000 bytes
- Registration: Cached
- Precision: FP16
- Reference offered load: 0.5
- Distribution: Uniform
- Worker label: 1
- Seed: 46
- Requests: 200

| Metric | Result |
|---|---:|
| TCP mean response latency | 530.43 microseconds |
| RDMA mean response latency | 159.69 microseconds |
| Mean response latency reduction | 69.89% |
| P95 latency reduction | 65.19% |
| CPU service reduction | 96.25% |
| Throughput improvement | 0.93% |

### Negative Findings

- Mean response latency regressed in 1,055 comparisons.
- P95 response latency regressed in 1,630 comparisons.
- Mean queueing latency regressed in 7,930 comparisons.
- Worst analytical latency regression: 68.21%.
- Worst simulated mean response latency regression: 7.38%.
- Average throughput improvement was only 0.64%.

Reducing host preparation costs may cause requests to become network-ready earlier, potentially increasing shared-link queueing while reducing overall response latency.

This is a plausible model-based explanation rather than an independently established causal finding.

### Validation

Recorded source revision:

`a5d40adf1f79def2a626dec9a939b503322e387a`

Execution environment:

- Date: December 14, 2026
- Python: 3.11.18
- Processor: AMD EPYC 7763
- Full regression duration: 5.959 seconds
- Full internal artifact manifest: 14,422 files

Both pilot and full verification reports passed.

The prior artifact audit matched compressed archive SHA-256 fingerprints, 20 accessible manifest entries per archive and selected pooled CSV statistics.

The audit did not independently rehash every internal file or rerun every simulation.

### Scientific Limitations

- All E08 results are analytical or simulated.
- Timing coefficients are illustrative and not hardware-calibrated.
- The 100% intermediate host-copy reduction follows from model assumptions.
- Worker labels do not independently change aggregate arrival rates.
- Removing the redundant worker-count dimension leaves 2,160 contention configurations including seed repetitions.
- TCP registration-mode controls are redundant.
- Baselines are reused across candidate configurations.
- Matched request pairs are not independent statistical observations.
- No physical RDMA hardware, actual RDMA verbs, GPUDirect RDMA or complete RoCEv2 congestion control is implemented.
- No statistical significance claims are established.

---

## Reproducibility

FabricLLM AI uses automated GitHub Actions workflows, configuration-controlled experiments, recorded execution environments and regression testing.

Experimental artifacts include:

- Configuration snapshots
- Runtime environment information
- Raw experimental records
- Workload fingerprints
- Statistical summaries
- Research figures
- Git commit identifiers
- Regression test reports
- Verification reports
- SHA-256 artifact manifests

### Regression Validation

| Experiment | Passing Tests |
|---|---:|
| E06 | 564 |
| E07 | 614 |
| E08 | 692 |

The cumulative number of successful pytest executions across the eight recorded full workflows is 2,194.

This is not a count of unique tests.

The latest regression suite contains 692 passing test cases.

### Available Workflows

| Workflow | Purpose |
|---|---|
| research-inference-profiling.yml | Transformer inference profiling |
| research-cache-migration.yml | KV-cache migration |
| research-native-memory.yml | Native C++ memory benchmarking |
| research-memory-hierarchy.yml | Heterogeneous memory simulation |
| research-interconnect.yml | PCIe, CXL and fabric scheduling |
| research-disaggregated.yml | Disaggregated inference evaluation |
| research-distributed.yml | Distributed communication |
| research-rdma.yml | RDMA communication |

The workflows support pilot and full experiment modes.

### Installation

```bash
git clone https://github.com/lgcchandu/fabricllm-ai.git
cd fabricllm-ai

python -m pip install -r requirements.txt
```

### Running Automated Tests

```bash
python -m pytest tests/ -v
```

Generate a machine-readable regression report:

```bash
python -m pytest tests/ -v \
  --junitxml=pytest-report.xml
```

### Reproducing E08

```bash
python -m experiments.run_e08 \
  --mode pilot \
  --output-dir results/e08-pilot

python -m experiments.analyze_e08 \
  --output-dir results/e08-pilot

python -m experiments.verify_e08 \
  --output-dir results/e08-pilot
```

For the full experiment, use `--mode full` and a separate empty output directory.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python, C++17 |
| Machine learning | PyTorch, Hugging Face Transformers |
| Numerical computing | NumPy, SciPy |
| Systems | Linux, multithreading |
| Build automation | CMake |
| Performance research | Runtime profiling, memory benchmarking |
| Simulation | SimPy, discrete-event simulation |
| Statistical analysis | Python, NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Testing | pytest, CTest |
| Automation | GitHub Actions |
| Version control | Git |

---

## Research Limitations

- CPU-based inference does not represent production GPU inference.
- Synthetic workloads do not represent production serving traffic.
- Local cache migration does not measure physical network transport.
- PCIe, CXL and collective communication results are analytical estimates.
- Heterogeneous memory, fabric scheduling and disaggregated inference results are simulations.
- Simulated FP16 transfers exclude conversion overhead and potential model-quality degradation.
- Static worker allocations exclude dynamic production scheduling mechanisms.
- Timing coefficients and SLO targets are illustrative.
- Reused workload traces and baseline executions are not independent observations.
- Reported improvements are descriptive and configuration-specific.
- No physical CXL, RDMA, IPU or DPU hardware validation has been performed.

---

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
- [x] Disaggregated prefill and decode architecture
- [x] Matched inference evaluation
- [x] Distributed collective communication
- [x] RDMA and RoCEv2 communication modeling

### Planned

- [ ] IPU/DPU offload simulation
- [ ] Adaptive fabric scheduling
- [ ] Multi-tenant KV-cache isolation
- [ ] Agentic AI infrastructure security
- [ ] Integrated inference evaluation
- [ ] Independent technical research report

---

## Research Interests

- AI systems and inference infrastructure
- Computer architecture
- Memory systems and heterogeneous computing
- Distributed systems
- High-performance data movement
- Resource-efficient machine learning
- Secure AI infrastructure

---

## Author

**Lohit Chandu Golli**

PhD Student - Technology and Artificial Intelligence  
M.S. in Computer Science

GitHub: https://github.com/lgcchandu

---

## License

MIT License.

---

## Research Disclaimer

FabricLLM AI is an independent research project under active development.

It is not affiliated with Intel, Keysight or any other commercial hardware vendor.

The research has not undergone academic peer review.

Measured, simulated and analytical results are explicitly distinguished throughout the project.

All reported findings should be interpreted within the experimental assumptions, configurations and limitations documented in this repository.
