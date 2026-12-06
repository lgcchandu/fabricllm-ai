# FabricLLM AI — System Architecture

**Author:** Lohit Chandu Golli
**Version:** 0.1.0-design
**Date:** December 2026
**Status:** Proposed architecture

## 1. Architectural Objectives

FabricLLM AI investigates distributed LLM inference,
KV-cache management, memory architecture, interconnect
performance, accelerator offloading, and tenant isolation.

The architecture separates real software measurements
from parameterized hardware simulations.

Primary design goals:

- Modular and reproducible experiments.
- Explicit performance measurement boundaries.
- CPU-compatible initial implementation.
- Configurable workload and hardware parameters.
- Measured and simulated results stored separately.
- Testable software-level security policies.
- Extensibility toward real accelerator testbeds.

## 2. System Architecture

```mermaid
flowchart TD
    W[Workload Generator] --> S[Request Scheduler]
    S --> P[Prefill Worker]
    P --> K[KV Cache Manager]
    K --> T[Transport Interface]
    T --> D[Decode Worker]
    D --> O[Generated Tokens]

    T --> IPC[Measured IPC and TCP]
    T --> SHM[Measured Shared Memory]
    T --> SIM[Simulated Interconnect]

    SIM --> PCIE[PCIe Model]
    SIM --> CXL[CXL Model]
    SIM --> RDMA[RDMA-Class Model]
    SIM --> DPU[IPU and DPU Offload Model]

    K --> MH[Memory Hierarchy Simulator]
    MH --> SRAM[SRAM Tier]
    MH --> DRAM[DRAM Tier]
    MH --> HOST[Host Memory Tier]

    SEC[Tenant Authorization] --> K
    SEC --> T

    P --> MET[Metrics Collector]
    K --> MET
    T --> MET
    D --> MET
    SIM --> MET
    MH --> MET
    SEC --> MET

    MET --> RAW[Raw Experiment Records]
    RAW --> ANA[Statistical Analysis]
    ANA --> REP[Research Report]
```

## 3. Execution Modes

### 3.1 Monolithic Inference

Prefill and decode execute within the same model process.

The KV cache remains local to that process.

This mode provides the primary measured baseline.

### 3.2 Disaggregated Inference

Prefill and decode execute in separate processes.

The prefill worker processes input tokens and produces
the initial KV cache.

The cache and required generation state are transferred
to the decode worker.

The decode worker continues autoregressive generation.

The prototype must preserve:

- Model identity and revision.
- Cache tensor shapes and data types.
- Token history and sequence positions.
- Attention masks where required.
- Generation configuration.
- Request and tenant identifiers.

Deterministic output equivalence will be checked against
monolithic inference before performance comparisons.

### 3.3 Simulated Architecture

Measured workload characteristics may be used as inputs
to configurable architecture models.

Simulated results must not be described as measurements
from physical PCIe, CXL, RDMA, IPU, or DPU hardware.

## 4. Component Specifications

### 4.1 Workload Generator

Responsibilities:

- Generate deterministic input workloads.
- Configure prompt and output token lengths.
- Assign request and tenant identifiers.
- Generate sequential and concurrent request traces.
- Support fixed random seeds.

Prompt lengths will be measured using the actual tokenizer.

### 4.2 LLM Inference Engine

Initial model:

Qwen/Qwen2.5-Coder-0.5B-Instruct

Initial execution environment:

- PyTorch
- Hugging Face Transformers
- CPU
- Float32
- Deterministic greedy generation

The model revision and compatible dependency versions
must be recorded before benchmark execution.

The engine will expose separate prefill and decode
operations using model-specific cache interfaces.

### 4.3 Performance Profiler

Responsibilities:

- Measure prefill duration.
- Measure individual decode-step durations.
- Measure end-to-end request latency.
- Record generated token counts.
- Calculate token throughput.
- Sample process resident memory.
- Collect PyTorch operator-level profiling data.

Profiling overhead will be evaluated separately from
normal benchmark timing.

### 4.4 KV-Cache Manager

Responsibilities:

- Inspect cache tensor shapes.
- Calculate logical tensor storage.
- Record cache data types.
- Serialize and reconstruct cache state.
- Track request and tenant ownership.
- Evaluate cache transfer overhead.
- Support optional compression experiments.

Logical tensor bytes, serialized bytes, and process
memory consumption are distinct measurements.

Shared storage must be considered when estimating
unique allocated tensor memory.

### 4.5 Transport Interface

Planned measured transport mechanisms:

- In-process baseline.
- Local interprocess communication.
- TCP loopback.
- Shared-memory transfer.

Shared memory may avoid some data copies, but the
prototype must not claim end-to-end zero-copy behavior
unless demonstrated.

Transport measurements will separate:

- Serialization time.
- Transfer time.
- Deserialization time.
- Total cache migration time.

### 4.6 Interconnect Simulator

The simulator will model:

- Link bandwidth.
- Fixed propagation and processing latency.
- Transfer size.
- Link contention.
- Queueing delay.
- Configurable scheduling policies.

An initial uncontended transfer model is:

T_transfer = L_fixed + S / B_effective

Where:

- T_transfer: transfer duration in seconds.
- L_fixed: fixed latency in seconds.
- S: payload size in bytes.
- B_effective: effective bandwidth in bytes per second.

Queueing and contention will be introduced through
discrete-event simulation.

PCIe, CXL, and RDMA-class configurations will use
explicit assumptions rather than undocumented
hardware performance claims.

### 4.7 Heterogeneous Memory Simulator

The simulator will represent configurable memory tiers:

- Fast SRAM-like tier.
- Local DRAM-like tier.
- Host or remote memory tier.

Each tier will define:

- Capacity in bytes.
- Access latency.
- Effective bandwidth.
- Allocation and eviction policies.

Planned placement policies:

- Least Recently Used.
- First In First Out.
- Capacity-aware placement.

Metrics:

- Cache hit rate.
- Cache miss rate.
- Eviction count.
- Migration volume.
- Modeled access latency.

### 4.8 IPU/DPU Offload Model

The offload model will compare:

- Host-managed data movement.
- Hypothetical accelerator-assisted data movement.

Configurable parameters:

- Host processing cost.
- Accelerator processing cost.
- Transfer setup overhead.
- Link bandwidth.
- Accelerator queue capacity.

The model will account for offload setup and execution
costs rather than assuming that offloading is always
beneficial.

No physical IPU or DPU acceleration is claimed.

### 4.9 Collective Communication

Planned communication patterns:

- All-Reduce.
- All-to-All.

Initial experiments will use small CPU-based distributed
process groups where supported.

Separate simulations will investigate larger network
configurations and contention scenarios.

CPU communication results must not be presented as
GPU-cluster or physical RDMA measurements.

### 4.10 Security and Tenant Isolation

The prototype will enforce software-level authorization
at cache allocation, retrieval, migration, and deletion.

Security design:

- Explicit tenant ownership.
- Request-scoped cache identifiers.
- Deny-by-default authorization.
- Tenant-scoped cache lookup.
- Audit records for access decisions.
- Validation of cache metadata.

Controlled tests will evaluate unauthorized cross-tenant
access attempts and malformed requests.

This design does not establish hardware-backed memory
isolation, cryptographic attestation, or production-grade
confidential computing.

## 5. Experimental Data Flow

1. Load experiment configuration.
2. Record environment and software metadata.
3. Initialize deterministic workloads.
4. Load and warm up the model.
5. Execute selected benchmark configurations.
6. Collect raw performance measurements.
7. Validate output correctness.
8. Store raw experiment records.
9. Calculate statistical summaries.
10. Generate research figures and reports.

## 6. Native C++ Benchmarking

C++17 benchmarks will characterize:

- Sequential memory access.
- Random memory access.
- Pointer-chasing latency.
- Memory-copy bandwidth.
- Working-set size sensitivity.

Compiler settings, optimization levels, working-set
sizes, repetitions, and hardware metadata will be recorded.

Benchmarks will prevent dead-code elimination through
observable computation results.

## 7. Architecture Validation

Validation requirements include:

- Deterministic inference output checks.
- Cache serialization round-trip tests.
- Tensor shape and data-type validation.
- Transfer-size consistency checks.
- Simulator analytical sanity checks.
- Memory capacity and eviction invariants.
- Tenant authorization tests.
- Explicit handling of failed experiments.

## 8. Deployment Strategy

Initial development:

- Python 3.11.
- Linux-based GitHub Actions runners.
- CPU-only model execution.
- Native C++ compiler.
- Reproducible dependency configuration.

Future deployment:

- Docker containers.
- Multiple physical inference hosts.
- GPU-compatible serving runtimes.
- Hardware-backed interconnect testbeds.

Future deployment targets are conditional on available
infrastructure.

## 9. Known Limitations

- Commodity CPU performance does not represent GPU
  accelerator performance.
- Local processes do not represent a production cluster.
- Parameterized simulations require calibration before
  making hardware-specific predictions.
- Software access control is not a hardware security boundary.
- Small-model results may not generalize to larger LLMs.

## 10. Research Integrity

All reported findings must be traceable to experimental
records and versioned source code.

Measured results, simulated results, analytical estimates,
and research hypotheses must remain clearly distinguished.

This document describes the proposed architecture.
Implementation status will be updated as components
are developed and validated.
