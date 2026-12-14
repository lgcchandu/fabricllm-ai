# E08 - RDMA and RoCEv2 Communication Modeling

## 1. Research Identity

- Project: FabricLLM AI
- Experiment: E08
- Development stage: 13
- Researcher: Lohit Chandu Golli
- Measurement types: Analytical and simulated
- Status: Pilot and full software validation completed
- Execution date: December 14, 2026

---

## 2. Research Objective

E08 investigates communication costs associated with distributed LLM inference and KV-cache migration.

The experiment compares conventional TCP communication against simplified RDMA Read, RDMA Write and RDMA Send models over an illustrative Ethernet network.

The objective is to understand communication trade-offs rather than claim measured RDMA hardware performance.

---

## 3. Research Questions

- RQ1: How does modeled host memory copying affect end-to-end communication latency?
- RQ2: When can memory registration overhead offset modeled RDMA benefits?
- RQ3: How does MTU affect packetization efficiency?
- RQ4: How does KV-cache precision influence network payload and migration latency?
- RQ5: How does shared-link contention affect mean and tail latency?
- RQ6: How do protocol assumptions influence modeled endpoint CPU service demand?

---

## 4. Hypotheses

H1: Cached-registration RDMA may reduce modeled latency relative to the conventional TCP baseline.

H2: Per-transfer registration may reduce or eliminate RDMA advantages for small messages.

H3: Jumbo MTU configurations may reduce packetization overhead for sufficiently large transfers.

H4: FP16 KV-cache representation reduces payload size by 50 percent relative to FP32.

H5: Higher offered load increases queueing pressure, although finite-trace results depend on arrival patterns.

H6: One-sided RDMA reduces modeled responder CPU demand under the specified steady-state data-path assumptions.

These hypotheses are evaluated within the analytical and simulated model.

They are not physical hardware performance claims.

---

## 5. Communication Architecture

```mermaid
flowchart TD
    A[LLM KV-Cache Migration] --> B[Precision-Aware Payload]
    B --> C[TCP Baseline]
    B --> D[RDMA Read]
    B --> E[RDMA Write]
    B --> F[RDMA Send]
    C --> G[Packetization Model]
    D --> G
    E --> G
    F --> G
    G --> H[Analytical Transfer Cost]
    H --> I[FIFO Network Simulation]
    I --> J[Matched Protocol Comparison]
    J --> K[Statistical Analysis]
    K --> L[Artifact Verification]
```

---

## 6. Analytical Methodology

Total latency is modeled as the sum of:

- Propagation latency.
- Network serialization latency.
- Host memory copying.
- Memory registration.
- Initiator CPU service.
- Responder CPU service.

The model assumes serial latency decomposition.

```text
Total latency =
    Propagation latency
  + Serialization latency
  + Memory copy latency
  + Registration latency
  + Initiator CPU service
  + Responder CPU service
```

Network serialization uses wire-equivalent bytes divided by effective network bandwidth.

```text
Effective bandwidth =
    Nominal bandwidth * Link efficiency
```

```text
Serialization time in microseconds =
    Wire bytes * 8
    / (Bandwidth in Gbps * 1000 * Link efficiency)
```

The default efficiency coefficient is 0.85.

It represents illustrative capacity derating beyond explicit packetization overhead.

---

## 7. Protocol Assumptions

| Protocol | Host Copies | Propagation Traversals | Responder CPU Multiplier |
|---|---:|---:|---:|
| TCP | 2 | 1 | 1 |
| RDMA Read | 0 | 2 | 0 |
| RDMA Write | 0 | 1 | 0 |
| RDMA Send | 0 | 1 | 1 |

The zero-copy assumption refers to avoiding intermediate host-managed copies, not eliminating memory movement.

The TCP baseline represents a conventional copied data path.

It does not represent every modern TCP stack.

Zero responder CPU demand represents a simplified one-sided steady-state data path.

It does not eliminate connection management, registration or synchronization.

---

## 8. Default Analytical Coefficients

| Parameter | Value |
|---|---:|
| Link efficiency | 0.85 |
| Propagation latency | 1 microsecond |
| Memory bandwidth | 400 Gbps |
| TCP endpoint CPU setup | 5 microseconds |
| TCP endpoint CPU cost | 0.015 microseconds/KiB |
| RDMA endpoint CPU setup | 1 microsecond |
| RDMA endpoint CPU cost | 0.001 microseconds/KiB |
| Registration fixed cost | 8 microseconds/region |
| Registration page cost | 0.02 microseconds/page |
| Memory page size | 4096 bytes |

These coefficients are illustrative research assumptions.

They are not calibrated hardware measurements.

CPU service coefficients exclude separately modeled copying and registration costs.

---

## 9. Memory Registration

Two registration scenarios are evaluated.

### Cached Registration

Required memory regions are assumed to be registered before the modeled transfer begins.

The transfer incurs no additional registration latency.

### Per-Transfer Registration

Two aligned memory regions are registered for every transfer, one at each endpoint.

```text
Registered pages =
    2 * ceil(Payload bytes / Page size)
```

```text
Registration latency =
    2 * Fixed registration cost
    + Registered pages * Per-page registration cost
```

The model excludes registration cache eviction, deregistration, connection establishment and page faults.

---

## 10. Ethernet and RoCEv2 Packetization

The packetization model includes:

- Ethernet header and FCS.
- Preamble and interframe gap.
- IPv4 header.
- TCP or UDP transport header.
- Simplified RDMA transport headers.
- Invariant CRC.
- Minimum Ethernet frame padding.
- Four-byte RDMA payload alignment.
- One modeled RDMA Read request packet.

Standard and jumbo IP MTUs of 1500 and 9000 bytes are evaluated.

RDMA extended headers are conservative fixed allowances.

The model does not implement exact first, middle and last packet formats.

TCP acknowledgements and RDMA completion acknowledgements are excluded.

### Wire Efficiency

```text
Wire efficiency percentage =
    100 * Payload bytes / Total wire bytes
```

### Payload Goodput

```text
Payload goodput in Gbps =
    Payload bytes * 8
    / (Total latency in microseconds * 1000)
```

---

## 11. KV-Cache Payload Model

The reference model uses:

- 24 transformer layers.
- 2 KV heads.
- Head dimension 64.
- FP32 or FP16 representation.

KV-cache bytes are calculated as:

```text
KV-cache bytes =
    2 * Layers
      * KV heads
      * Head dimension
      * Sequence length
      * Batch size
      * Bytes per element
```

The leading factor of two accounts for keys and values.

FP32 requires 24576 bytes per token.

FP16 requires 12288 bytes per token.

### Reference Payload Sizes

| Sequence Length | FP32 | FP16 |
|---:|---:|---:|
| 32 | 0.75 MiB | 0.375 MiB |
| 128 | 3 MiB | 1.5 MiB |
| 512 | 12 MiB | 6 MiB |
| 1024 | 24 MiB | 12 MiB |
| 2048 | 48 MiB | 24 MiB |
| 4096 | 96 MiB | 48 MiB |

The model excludes allocator metadata, fragmentation, precision conversion and compression overhead.

---

## 12. Network Simulation

A single shared serialized network resource is modeled.

Transfers are ordered by network readiness.

Host preparation and completion overhead may overlap across requests.

Only one transfer occupies the modeled network at a time.

There is no independent CPU-core scheduler.

### Scheduling Equations

```text
Ready time =
    Arrival time + Preparation time
```

```text
Network start time =
    max(Ready time, Previous network end time)
```

```text
Network end time =
    Network start time + Serialization time
```

```text
Completion time =
    Network end time + Completion overhead
```

```text
Queueing latency =
    Network start time - Ready time
```

```text
Response latency =
    Completion time - Arrival time
```

Worker identifiers label logical traffic sources.

Changing worker count alone does not change aggregate arrival rates or impose outstanding-request limits.

Consequently, worker-count variants are not evidence of physical worker scalability.

---

## 13. Workload Generation

Open-loop arrivals use seeded exponential intervals.

Two arrival patterns are evaluated:

- Uniform-rate Poisson arrivals.
- Alternating high-rate and low-rate burst phases.

Independent random generators control payload choices and arrival intervals.

The reference service time is calculated from expected FP32 TCP serialization cost.

FP32 and FP16 workload variants share the reference arrival process within otherwise matched configurations.

Offered load is relative to this reference, not necessarily the realized utilization of each protocol.

---

## 14. Experimental Design

### Analytical Factors

- Protocols: TCP, RDMA Read, RDMA Write and RDMA Send.
- Bandwidths: 25, 50, 100, 200 and 400 Gbps.
- Payload sizes: 4 KiB to 256 MiB.
- MTU: 1500 and 9000 bytes.
- Registration: Cached and per transfer.

### Cache Migration Factors

- Sequence lengths: 32, 128, 512, 1024, 2048 and 4096.
- Precision: FP32 and FP16.
- Protocol, bandwidth, MTU and registration configurations.

### Contention Factors

- Bandwidths: 25, 100 and 400 Gbps.
- MTU: 1500 and 9000 bytes.
- Worker labels: 1, 4, 8, 16 and 32.
- Offered loads: 0.5, 0.9 and 1.2.
- Distributions: Uniform and bursty.
- Registration: Cached and per transfer.
- Precision: FP32 and FP16.
- Seeds: 42 through 46.
- Requests per full trace: 200.
- Burst length: 25.

### Pilot Coverage

- 32 protocol analytical configurations.
- 32 cache analytical configurations.
- 8 workload traces.
- 8 TCP baseline executions.
- 24 RDMA candidate executions.
- 24 matched comparisons.
- 960 matched request pairs.
- 96 total analytical and simulated executions.

### Full Coverage

- 480 protocol analytical configurations.
- 960 cache analytical configurations.
- 1800 workload traces.
- 1800 TCP baseline executions.
- 10800 RDMA candidate executions.
- 10800 matched comparisons.
- 2160000 matched request pairs.
- 14040 total analytical and simulated executions.

Deterministic analytical configurations do not require random-seed repetitions.

Baseline reuse and repeated worker labels mean comparison and request-pair counts must not be interpreted as independent observations.

TCP registration-mode variants are retained for factorial completeness, although TCP does not use the modeled RDMA registration mechanism.

---

## 15. Evaluation Metrics

### Analytical Metrics

- Total communication latency.
- Serialization latency.
- CPU service demand.
- Memory copy cost.
- Registration cost.
- Wire-equivalent bytes.
- Packet count.
- Wire efficiency.
- Payload goodput.

### Simulation Metrics

- Mean response latency.
- P50, P90, P95 and P99 response latency.
- Queueing latency.
- Network utilization.
- Payload throughput.
- Wire throughput.
- Workload completion time.
- Modeled CPU service equivalent cores.

CPU service equivalent cores is a service-demand estimate, not measured CPU utilization.

---

## 16. Matched Comparison Methodology

Every candidate protocol receives the same request trace as its corresponding TCP baseline.

Comparisons retain:

- Identical request IDs.
- Identical payload sizes.
- Identical arrival timestamps.
- Identical worker identifiers.
- Identical network bandwidth.
- Identical MTU.

TCP baseline simulations are reused across RDMA candidate protocols and registration modes.

Native completion windows measure workload completion performance.

Common observation windows verify equal aggregate payload throughput when equal payload volumes complete within the same time window.

---

## 17. Statistical Analysis

Results use descriptive statistics:

- Arithmetic mean.
- Sample standard deviation across seeds.
- Minimum and maximum.
- Positive, negative and tied outcomes.
- Undefined metric counts.

### Reduction Formula

```text
Reduction percentage =
    100 * (1 - Candidate value / Baseline value)
```

### Throughput Improvement Formula

```text
Improvement percentage =
    100 * (Candidate value / Baseline value - 1)
```

Undefined percentage reductions are retained as null rather than silently converted to zero.

No statistical significance or causal claims are made.

Pooled statistics weight individual recorded configurations equally.

---

## 18. Software Verification

The verification pipeline checks:

- Configuration SHA256 fingerprint.
- Exact analytical factorial inventories.
- Analytical packetization and latency calculations.
- KV-cache payload calculations.
- Trace fingerprints.
- Baseline and candidate inventories.
- FIFO scheduling and timing conservation.
- Payload and wire-byte conservation.
- Latency distributions.
- Matched request pairs.
- Selected pooled statistical means.
- Figure file inventory.
- Artifact SHA256 fingerprints.

Verification does not establish physical network accuracy or independently validate every model assumption.

---

## 19. Reproduction

Run the regression suite:

```bash
python -m pytest tests -v
```

Run the pilot:

```bash
python -m experiments.run_e08 \
  --mode pilot \
  --output-dir results/e08-pilot

python -m experiments.analyze_e08 \
  --output-dir results/e08-pilot

python -m experiments.verify_e08 \
  --output-dir results/e08-pilot
```

Run the full experiment:

```bash
python -m experiments.run_e08 \
  --mode full \
  --output-dir results/e08-full

python -m experiments.analyze_e08 \
  --output-dir results/e08-full

python -m experiments.verify_e08 \
  --output-dir results/e08-full
```

The output directory must be empty before execution.

### GitHub Actions

Workflow:

`.github/workflows/research-rdma.yml`

Workflow name:

`Research - RDMA Communication`

Supported modes:

- pilot
- full

---

## 20. Research Figures

- protocol_latency
- registration_sensitivity
- mtu_efficiency
- cache_precision
- contention_tail_latency
- cpu_service_demand

Each figure is exported in PNG and PDF format.

The experiment generates 12 figure files.

---

## 21. Experimental Validation Results

Both pilot and full workflows completed successfully according to the recorded validation reports.

| Metric | Pilot | Full |
|---|---:|---:|
| Tests passed | 692 | 692 |
| Failures | 0 | 0 |
| Errors | 0 | 0 |
| Skipped tests | 0 | 0 |
| Regression duration | 6.104 s | 5.959 s |
| Analytical records | 64 | 1440 |
| Workload traces | 8 | 1800 |
| Baseline simulations | 8 | 1800 |
| Candidate simulations | 24 | 10800 |
| Matched request pairs | 960 | 2160000 |
| Total executions | 96 | 14040 |
| Figure files | 12 | 12 |
| Verification | Passed | Passed |

### Execution Environment

- Processor: AMD EPYC 7763
- Python: 3.11.18
- Execution date: December 14, 2026

Recorded source revision:

`a5d40adf1f79def2a626dec9a939b503322e387a`

Both runs recorded the same source revision.

---

## 22. Experimental Findings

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

These results are arithmetic means of configuration-level percentage improvements.

Pilot and full matrices differ in scope.

Their pooled averages are not a direct matched comparison.

---

## 23. Memory Registration Results

| Protocol | Registration | Mean Latency Reduction | P95 Reduction | CPU Service Reduction |
|---|---|---:|---:|---:|
| Read | Cached | 21.20% | 16.75% | 96.34% |
| Read | Per transfer | 17.26% | 14.28% | 96.34% |
| Write | Cached | 20.23% | 15.76% | 96.34% |
| Write | Per transfer | 16.29% | 13.29% | 96.34% |
| Send | Cached | 21.22% | 16.90% | 92.69% |
| Send | Per transfer | 17.28% | 14.38% | 92.69% |

Cached registration improves pooled mean latency reduction by approximately 3.94 percentage points across all three modeled RDMA protocols.

Registration overhead is therefore an important component of the modeled communication cost.

---

## 24. Maximum Analytical Improvement

Record identifier: A00339

| Parameter | Value |
|---|---|
| Protocol | RDMA Write |
| Bandwidth | 400 Gbps |
| MTU | 9000 bytes |
| Payload | 4096 bytes |
| Registration | Cached |
| Latency reduction | 81.53% |

This is a selected analytical configuration.

It does not establish physical RDMA latency.

---

## 25. Maximum Simulated Improvement

Record identifier: C09057

| Parameter | Value |
|---|---|
| Protocol | RDMA Write |
| Bandwidth | 400 Gbps |
| MTU | 9000 bytes |
| Registration | Cached |
| Precision | FP16 |
| Reference offered load | 0.5 |
| Distribution | Uniform |
| Worker label | 1 |
| Seed | 46 |
| Requests | 200 |

### Results

| Metric | Value |
|---|---:|
| TCP mean response latency | 530.43 us |
| RDMA mean response latency | 159.69 us |
| Mean latency reduction | 69.89% |
| P95 latency reduction | 65.19% |
| CPU service reduction | 96.25% |
| Payload throughput improvement | 0.93% |

This configuration maximizes the recorded simulated mean response latency reduction.

It is not necessarily optimal for every metric.

---

## 26. Outcome Distribution

| Metric | Improved | Regressed |
|---|---:|---:|
| Mean response latency | 9745 | 1055 |
| P50 response latency | 9675 | 1125 |
| P95 response latency | 9170 | 1630 |
| P99 response latency | 9305 | 1495 |
| CPU service demand | 10800 | 0 |
| Payload throughput | 10125 | 675 |
| Mean queueing latency | 2870 | 7930 |
| Analytical latency | 300 | 60 |

The analytical comparison count is 360.

The simulated matched comparison count is 10800.

These are descriptive configuration outcomes rather than independent physical observations.

---

## 27. Negative Findings

E08 records several important regressions:

- Worst analytical latency regression: 68.21%.
- Worst simulated mean response latency regression: 7.38%.
- Mean response latency regressed in 1055 comparisons.
- P95 latency regressed in 1630 comparisons.
- Mean queueing latency regressed in 7930 comparisons.
- Mean queueing latency increased by 3.83% across the pooled full results.
- Mean payload throughput improved by only 0.64%.

These findings demonstrate that reducing endpoint service costs does not necessarily eliminate shared-link bottlenecks.

### Queueing Interpretation

Lower preparation costs can make a request network-ready earlier.

If the network remains occupied, the request may experience more queueing while still achieving lower total response latency.

This explanation is consistent with the scheduler architecture but is not an independently established causal finding.

---

## 28. Research Interpretation

### RQ1 - Host Memory Copying

The analytical model assigns two intermediate host copies to the conventional TCP baseline and zero to RDMA.

The modeled copy reduction is therefore a direct consequence of the assumptions.

### RQ2 - Memory Registration

Cached registration produces greater pooled mean latency improvements than per-transfer registration.

Registration overhead can offset modeled RDMA benefits.

### RQ3 - MTU

Larger MTUs reduce packet counts and modeled header overhead for sufficiently large payloads.

The magnitude of any physical performance improvement remains unverified.

### RQ4 - KV-Cache Precision

FP16 reduces the modeled cache payload by exactly 50% relative to FP32 for the same tensor dimensions.

This does not establish equivalent model quality.

### RQ5 - Shared-Link Contention

The experiment records both latency improvements and queueing regressions.

Shared-link contention remains relevant even when endpoint service costs decrease.

### RQ6 - CPU Service Demand

The full experiment records an average modeled CPU service reduction of 95.13%.

This is a service-demand estimate derived from illustrative coefficients, not measured CPU utilization.

---

## 29. Independent Artifact Audit

The prior artifact audit examined:

- Pilot and full regression XML reports.
- Compressed archive SHA256 fingerprints.
- Twenty individually accessible manifest entries per archive.
- Selected pooled contention statistics.
- Recorded source revisions.
- Experimental verification reports.

The full internal manifest contains 14422 files.

The audit did not independently recalculate every internal file fingerprint.

It did not rerun every simulation or independently verify every statistical field.

The reported experimental results are accepted at the software-validation and reported-results level.

---

## 30. Scientific Limitations

E08 does not implement or measure:

- Physical RDMA hardware.
- Actual RoCEv2 protocol execution.
- InfiniBand verbs.
- GPUDirect RDMA.
- NIC-driven memory access.
- TCP congestion control.
- Priority Flow Control.
- Explicit Congestion Notification.
- Packet retransmission.
- Packet-level routing.
- Full-duplex directional scheduling.
- Independent CPU-core contention.
- Real GPU inference.
- Model-quality effects of reduced precision.

The analytical timing coefficients are not calibrated.

The shared network resource is a simplified abstraction.

Worker counts label traffic sources without changing aggregate arrivals.

Removing the redundant worker-count dimension leaves 2160 contention configurations including seed repetitions.

The 2160000 matched request pairs are not independent observations.

TCP registration-mode variants are redundant controls.

No statistical significance claims are established.

---

## 31. Implementation Inventory

| File | Purpose |
|---|---|
| interconnect/rdma_model.py | Analytical protocol costs |
| interconnect/roce_model.py | Ethernet and RoCEv2 packetization |
| interconnect/network_scheduler.py | FIFO contention simulation |
| interconnect/network_cache_migration.py | Precision-aware cache migration |
| configs/e08_experiment.json | Pilot and full matrices |
| experiments/run_e08.py | Experiment execution |
| experiments/analyze_e08.py | Statistics and research figures |
| experiments/verify_e08.py | Software verification |
| tests/test_rdma_communication.py | Analytical and regression tests |
| research/E08_RDMA_COMMUNICATION.md | Research methodology and findings |
| .github/workflows/research-rdma.yml | Automated workflow |

---

## 32. Acceptance Criteria

| Criterion | Status |
|---|---|
| Regression suite passes | Passed |
| Pilot matrix completes | Passed |
| Full matrix completes | Passed |
| Factorial inventories match | Passed |
| Analytical verification | Passed |
| Simulation verification | Passed |
| Artifact fingerprints available | Passed |
| Reported results reviewed | Completed within audit scope |
| Scientific limitations documented | Completed |

Software validation does not establish physical hardware accuracy.

---

## 33. Research Contribution

E08 extends FabricLLM AI with:

- Analytical RDMA communication modeling.
- Simplified RoCEv2 packetization.
- Memory registration sensitivity analysis.
- Precision-aware network migration.
- Shared-link contention simulation.
- Matched TCP and RDMA comparisons.
- Multi-seed descriptive statistics.
- Reproducible artifact verification.

The experiment contributes 1440 analytical configurations and 12600 simulated executions to the cumulative research framework.

The resulting cumulative experimental execution count is 17919.

The latest regression suite contains 692 passing tests.

---

## 34. Future Research

The next research stage will investigate IPU/DPU offloading architecture.

Planned topics include:

- Host CPU versus infrastructure processor execution.
- DMA and data movement costs.
- Infrastructure processor service capacity.
- Offload queueing and scheduling.
- Communication and computation overlap.
- Offload resource contention.
- Matched baseline and candidate evaluation.

Future work will retain the distinction between analytical, simulated and measured evidence.

---

## 35. References

- RFC 9293: Transmission Control Protocol.
  https://www.rfc-editor.org/rfc/rfc9293

- RFC 768: User Datagram Protocol.
  https://www.rfc-editor.org/rfc/rfc768

- RFC 791: Internet Protocol.
  https://www.rfc-editor.org/rfc/rfc791

- RFC 5040: A Remote Direct Memory Access Protocol Specification.
  https://www.rfc-editor.org/rfc/rfc5040

- IEEE 802.3 Ethernet standards.

- InfiniBand Trade Association:
  InfiniBand Architecture and RoCE specifications.

These references provide protocol background.

The illustrative timing coefficients are not claimed to originate from these standards.

---

## 36. Conclusion

E08 demonstrates how simplified communication models can be used to investigate RDMA-related latency, registration, packetization and resource contention trade-offs in distributed LLM inference infrastructure.

The experiment records substantial modeled latency and CPU service reductions under selected configurations.

It also records latency regressions, increased queueing and relatively modest throughput improvements.

These findings emphasize the importance of evaluating multiple performance metrics rather than optimizing a single communication cost.

All conclusions remain conditional on the documented analytical assumptions, simulated workloads and software verification scope.
