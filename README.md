# FabricLLM AI

### Distributed LLM Inference, Memory Systems, Interconnect Architecture, and Secure AI Infrastructure

![Status](https://img.shields.io/badge/Status-Under_Development-orange)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![C++](https://img.shields.io/badge/C++-17-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Research](https://img.shields.io/badge/Research-Independent-purple)

## 1. Overview

FabricLLM AI is an independent research project investigating
performance, scalability, memory efficiency, communication
overheads, and security in distributed large language model
(LLM) inference systems.

The project explores the intersection of:

- Distributed AI inference
- Computer architecture and memory subsystems
- Disaggregated prefill and decode execution
- KV-cache characterization and migration
- High-performance interconnects
- Heterogeneous memory architectures
- IPU/DPU-assisted computation models
- Collective communication
- Agentic AI platform security
- Hardware/software co-design

The framework is designed to combine measured software
experiments with explicitly parameterized architectural
simulations.

## 2. Research Motivation

Modern LLM serving systems face several challenges:

- Increasing memory requirements during inference.
- Growing KV-cache storage and transfer overhead.
- Memory bandwidth limitations.
- Communication bottlenecks between distributed workers.
- Resource contention under concurrent workloads.
- Host CPU orchestration overhead.
- Security risks in shared multi-tenant inference systems.

FabricLLM AI investigates these challenges through controlled
experiments, performance profiling, native systems
benchmarks, and discrete-event simulations.

## 3. Research Objectives

1. Characterize prefill and decode performance across
   different sequence lengths and workload configurations.

2. Quantify KV-cache memory consumption, growth, access
   patterns, and migration overhead.

3. Develop a proof-of-concept disaggregated inference
   architecture with separate prefill and decode workers.

4. Investigate heterogeneous memory placement and cache
   migration strategies.

5. Model bandwidth, latency, and queueing trade-offs
   associated with PCIe, CXL, and network fabric links.

6. Evaluate hypothetical IPU/DPU-assisted data movement
   and host-processing offload strategies.

7. Investigate collective communication and congestion
   behavior under distributed AI workloads.

8. Develop and evaluate tenant-aware KV-cache isolation
   and defensive security mechanisms.

9. Establish reproducible experimental methodologies
   for AI systems research.

## 4. Research Questions

| ID | Research Question |
|---|---|
| RQ1 | How do prefill and decode phases differ in computational and memory requirements? |
| RQ2 | How does sequence length influence KV-cache size and inference latency? |
| RQ3 | Under what conditions does disaggregated inference improve or degrade serving performance? |
| RQ4 | How do interconnect bandwidth and latency affect KV-cache migration? |
| RQ5 | How does heterogeneous memory placement influence cache access and migration costs? |
| RQ6 | Under which modeled conditions can IPU/DPU offloading reduce host overhead? |
| RQ7 | How does network congestion affect collective communication latency? |
| RQ8 | Can tenant-aware cache isolation prevent unauthorized cache access in the prototype? |

## 5. Research Hypotheses

The following hypotheses will be evaluated experimentally.

- H1: KV-cache storage increases approximately linearly
  with sequence length for a fixed model configuration.

- H2: Prefill and decode exhibit different computational
  and memory-access characteristics.

- H3: KV-cache transfer overhead can offset the benefits
  of disaggregated inference under constrained bandwidth.

- H4: Memory placement policies influence cache access
  latency and migration frequency.

- H5: Modeled accelerator offloading can reduce host
  processing overhead under specific workload assumptions.

- H6: Congestion-aware scheduling can improve tail
  latency under selected simulated traffic conditions.

- H7: Tenant-scoped authorization can prevent unauthorized
  cache access in controlled software-level tests.

These hypotheses are not established research findings.
Negative and inconclusive results will also be reported.

## 6. Proposed System Architecture

```mermaid
flowchart TD
    A[LLM Workload Generator] --> B[Request Scheduler]
    B --> C[Prefill Worker]
    C --> D[KV Cache Manager]
    D --> E[Transfer and Interconnect Layer]
    E --> F[Decode Worker]
    F --> G[Generated Output]

    D --> H[Memory Hierarchy Model]
    H --> H1[SRAM Model]
    H --> H2[DRAM Model]
    H --> H3[Host Memory Model]

    E --> I[PCIe and CXL Models]
    E --> J[RDMA-Class Transport Model]
    E --> K[IPU and DPU Offload Model]

    L[Tenant Isolation and Access Control] --> D
    L --> E

    C --> M[Performance Profiler]
    D --> M
    E --> M
    F --> M

    M --> N[Experimental Results]
    N --> O[Statistical Analysis]
```

This diagram represents the proposed architecture.
Individual components will be implemented and validated
incrementally.

## 7. Planned Research Modules

| Module | Description | Status |
|---|---|---|
| LLM Inference | CPU-based model execution | Planned |
| Workload Profiling | Prefill and decode characterization | Planned |
| KV-Cache Analysis | Memory size and transfer measurements | Planned |
| Native Benchmarks | C++ memory bandwidth and latency | Planned |
| Distributed Inference | Separate prefill and decode workers | Planned |
| Memory Architecture | Heterogeneous memory simulation | Planned |
| Interconnect Modeling | PCIe and CXL parameterized models | Planned |
| Transport Simulation | RDMA-class communication models | Planned |
| Collective Communication | All-Reduce and All-to-All evaluation | Planned |
| Accelerator Offloading | IPU/DPU architectural simulation | Planned |
| Platform Security | Tenant-aware cache isolation | Planned |
| Research Evaluation | Statistics and reproducibility | Planned |

## 8. Planned Technology Stack

### Programming and Systems

- Python 3.11
- C++17
- Linux
- Python multiprocessing
- TCP/IP sockets
- Shared memory

### AI and Machine Learning

- PyTorch
- Hugging Face Transformers
- Qwen2.5-Coder-0.5B-Instruct
- PyTorch Profiler
- PyTorch Distributed

### Architecture and Simulation

- SimPy
- Custom discrete-event simulators
- Trace-driven memory models
- Parameterized interconnect models
- Native C++ memory benchmarks

### Research and Evaluation

- NumPy
- Pandas
- SciPy
- Matplotlib
- psutil

### Software Engineering

- Pytest
- Docker
- GitHub Actions
- Git
- YAML-based configuration

### Future Extensions

Subject to infrastructure availability:

- vLLM
- SGLang
- ns-3
- gem5
- MPI
- Soft-RoCE
- DPDK
- Hardware-backed confidential computing

## 9. Experimental Design

| ID | Experiment | Primary Metrics |
|---|---|---|
| E01 | Prefill and decode profiling | Latency, throughput, memory |
| E02 | KV-cache characterization | Cache bytes, bytes per token |
| E03 | Native memory benchmark | Bandwidth, access latency |
| E04 | Disaggregated inference | TTFT, TPOT, end-to-end latency |
| E05 | KV-cache migration | Transfer time, serialization overhead |
| E06 | Interconnect simulation | Queueing, bandwidth, transfer latency |
| E07 | Memory hierarchy simulation | Hit rate, eviction, migration cost |
| E08 | IPU/DPU offload simulation | Modeled host overhead and latency |
| E09 | Collective communication | Completion time, tail latency |
| E10 | Congestion control | Queue depth, throughput, p99 latency |
| E11 | Tenant isolation | Unauthorized access rejection |
| E12 | Integrated evaluation | Performance and resource trade-offs |

## 10. Evaluation Metrics

### Inference Performance

- Time to First Token (TTFT)
- Time per Output Token (TPOT)
- End-to-end request latency
- Tokens per second
- Request throughput
- Median and tail latency

### Memory Performance

- KV-cache size
- Memory consumption
- Memory bandwidth
- Memory-access latency
- Cache hit and miss rates
- Cache eviction frequency
- Migration overhead

### Communication Performance

- Effective transfer bandwidth
- Serialization overhead
- Queueing delay
- Collective completion time
- Link utilization
- Modeled host-processing overhead

### Security Evaluation

- Authorized access success rate
- Unauthorized access rejection rate
- Cross-tenant access violations
- Isolation enforcement overhead

## 11. Proposed Repository Structure

```text
fabricllm-ai/
├── configs/
├── models/
├── workloads/
├── profiling/
├── inference/
├── memory/
├── interconnect/
├── networking/
├── accelerators/
├── security/
├── benchmarks/
│   └── cpp/
├── simulation/
├── evaluation/
├── scripts/
├── tests/
├── results/
├── research/
│   └── figures/
├── .github/
│   └── workflows/
├── requirements.txt
├── Dockerfile
├── README.md
└── LICENSE
```

The repository structure is a development plan.
Directories will be added as their implementations
become available.

## 12. Reproducibility Standards

Experiments will record, where applicable:

- Git commit identifier
- Model name and revision
- Software dependency versions
- Operating system and CPU information
- Available memory
- Experiment configuration
- Random seed
- Warm-up and repetition counts
- Raw measurements
- Statistical summaries
- Known limitations

Measured results and simulated results will be reported
separately.

Performance comparisons will use explicitly defined
baselines and consistent experimental conditions.

## 13. Experimental Results

No experimental results are available yet.

This section will be updated after implementation,
benchmark execution, and result verification.

## 14. Research Limitations

The initial implementation targets commodity CPU-based
computing environments.

PCIe, CXL, RDMA-class transport, and IPU/DPU behavior
will initially be represented through parameterized
simulation rather than physical hardware measurements.

Software-level isolation does not establish hardware-backed
confidentiality or production security guarantees.

Results from small-scale models and workloads may not
generalize to production-scale distributed AI systems.

The project does not claim hardware validation,
production deployment, or peer-reviewed publication.

## 15. Related Research Projects

FabricLLM AI builds on concepts explored in:

- [EdgeAgent AI](https://github.com/lgcchandu/edgeagent-ai)
- [Linux Memory Performance Research](https://github.com/lgcchandu/linux-memory-performance-research)

These projects provide complementary foundations in
LLM evaluation, resource-efficient inference, agentic AI,
memory characterization, and systems performance.

## 16. Research Deliverables

- Open-source research implementation
- Native C++ memory benchmarks
- Reproducible inference experiments
- Architectural and network simulators
- Defensive security evaluation
- Automated software tests
- Raw experimental measurements
- Statistical analysis and research visualizations
- Independent technical research report
- Reproducibility documentation
- Versioned GitHub research release

## 17. Author

**Lohit Chandu Golli**

Ph.D. Student — Technology and Artificial Intelligence

Research Interests:

- AI Systems
- Distributed LLM Inference
- Computer Architecture
- Memory Systems
- Hardware/Software Co-Design
- Secure Agentic AI

GitHub: https://github.com/lgcchandu

## 18. License

This project is licensed under the MIT License.

## 19. Disclaimer

FabricLLM AI is an independent research initiative.

It is not affiliated with, sponsored by, or endorsed by
any semiconductor manufacturer, cloud provider, or
AI infrastructure company.

All research findings will be reported with their
experimental assumptions and limitations.
