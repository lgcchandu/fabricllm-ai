# E08 — RDMA and RoCEv2 Communication Modeling

## 1. Research identity

- Project: FabricLLM AI
- Experiment: E08
- Development stage: 13
- Measurement types: Analytical and simulated
- Status: Implementation pending experimental validation

## 2. Research objective

E08 investigates communication costs associated with
distributed LLM inference and KV-cache migration.

The experiment compares conventional TCP communication
against simplified RDMA Read, RDMA Write and RDMA Send
models over an illustrative Ethernet network.

The objective is to understand communication trade-offs,
not to claim measured RDMA hardware performance.

## 3. Research questions

- RQ1: How does modeled host memory copying affect
  end-to-end communication latency?
- RQ2: When can memory registration overhead offset
  modeled RDMA benefits?
- RQ3: How does MTU affect packetization efficiency?
- RQ4: How does KV-cache precision influence network
  payload and migration latency?
- RQ5: How does shared-link contention affect mean
  and tail latency?
- RQ6: How do protocol assumptions influence modeled
  endpoint CPU service demand?

## 4. Hypotheses

H1: Cached-registration RDMA may reduce modeled latency
relative to the conventional TCP baseline.

H2: Per-transfer registration may reduce or eliminate
RDMA advantages for small messages.

H3: Jumbo MTU configurations may reduce packetization
overhead for sufficiently large transfers.

H4: FP16 KV-cache representation reduces payload size
by 50 percent relative to FP32.

H5: Higher offered load increases queueing pressure,
although finite-trace results depend on arrival patterns.

H6: One-sided RDMA reduces modeled responder CPU demand
under the specified steady-state data-path assumptions.

These are hypotheses and mathematical expectations,
not accepted experimental findings.

## 5. Communication architecture

```mermaid
flowchart TD
    A[LLM KV-cache migration] --> B[Precision-aware payload]
    B --> C[TCP baseline]
    B --> D[RDMA Read]
    B --> E[RDMA Write]
    B --> F[RDMA Send]
    C --> G[Packetization model]
    D --> G
    E --> G
    F --> G
    G --> H[Analytical transfer cost]
    H --> I[FIFO network simulation]
    I --> J[Matched protocol comparison]
    J --> K[Statistical analysis]
    K --> L[Artifact verification]
```

## 6. Analytical methodology

Total latency is modeled as the sum of:

- Propagation latency
- Network serialization latency
- Host memory copying
- Memory registration
- Initiator CPU service
- Responder CPU service

The model assumes serial latency decomposition.

Network serialization uses wire-equivalent bytes divided
by effective network bandwidth.

Effective bandwidth is nominal bandwidth multiplied by
an additional capacity efficiency coefficient.

The default coefficient is 0.85. It represents
illustrative capacity derating beyond explicit
packetization overhead.

## 7. Protocol assumptions

| Protocol | Host copies | Propagation traversals | Responder CPU multiplier |
|---|---:|---:|---:|
| TCP | 2 | 1 | 1 |
| RDMA Read | 0 | 2 | 0 |
| RDMA Write | 0 | 1 | 0 |
| RDMA Send | 0 | 1 | 1 |

The zero-copy assumption refers to avoiding intermediate
host-managed copies, not eliminating memory movement.

The TCP baseline represents a conventional copied data
path. It does not represent every modern TCP stack.

Zero responder CPU demand represents a simplified
one-sided steady-state data path. It does not eliminate
connection management, registration or synchronization.

## 8. Default analytical coefficients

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

CPU service coefficients exclude separately modeled
copying and registration costs.

## 9. Memory registration

Two registration scenarios are evaluated.

### Cached registration

Required memory regions are assumed to be registered
before the modeled transfer begins.

### Per-transfer registration

Two aligned memory regions are registered for every
transfer, one at each endpoint.

The model excludes registration cache eviction,
deregistration, connection establishment and page faults.

## 10. Ethernet and RoCEv2 packetization

The packetization model includes:

- Ethernet header and FCS
- Preamble and interframe gap
- IPv4 header
- TCP or UDP transport header
- Simplified RDMA transport headers
- Invariant CRC
- Minimum Ethernet frame padding
- Four-byte RDMA payload alignment
- One modeled RDMA Read request packet

Standard and jumbo IP MTUs of 1500 and 9000 bytes
are evaluated.

RDMA extended headers are conservative fixed allowances.
The model does not implement exact first, middle and
last packet formats.

TCP acknowledgements and RDMA completion acknowledgements
are excluded.

## 11. KV-cache payload model

The reference model uses:

- 24 transformer layers
- 2 KV heads
- Head dimension 64
- FP32 or FP16 representation

KV-cache bytes are calculated as:

    2 * layers * kv_heads * head_dimension
      * sequence_length * batch_size * bytes_per_element

The leading factor of two accounts for keys and values.

FP32 requires 24576 bytes per token.

FP16 requires 12288 bytes per token.

The model excludes allocator metadata, fragmentation,
precision conversion and compression overhead.

## 12. Network simulation

A single shared serialized network resource is modeled.

Transfers are ordered by network readiness.

Host preparation and completion overhead may overlap
across requests.

Only one transfer occupies the modeled network at
a time.

There is no independent CPU-core scheduler.

Worker identifiers label logical traffic sources.
Changing worker count alone does not change aggregate
arrival rates or impose outstanding-request limits.

Consequently, worker-count variants are not evidence
of physical worker scalability.

## 13. Workload generation

Open-loop arrivals use seeded exponential intervals.

Two arrival patterns are evaluated:

- Uniform-rate Poisson arrivals
- Alternating high-rate and low-rate burst phases

Independent random generators control payload choices
and arrival intervals.

The reference service time is calculated from expected
FP32 TCP serialization cost.

FP32 and FP16 workload variants share the reference
arrival process within otherwise matched configurations.

Offered load is relative to this reference, not
necessarily the realized utilization of each protocol.

## 14. Experimental design

### Pilot

- 32 protocol analytical configurations
- 32 cache analytical configurations
- 8 workload traces
- 8 TCP baseline executions
- 24 RDMA candidate executions
- 24 matched comparisons
- 960 matched request pairs
- 96 total analytical and simulated executions

### Full experiment

- 480 protocol analytical configurations
- 960 cache analytical configurations
- 1800 workload traces
- 1800 TCP baseline executions
- 10800 RDMA candidate executions
- 10800 matched comparisons
- 2160000 matched request pairs
- 14040 total analytical and simulated executions

The deterministic analytical configurations do not
require random-seed repetitions.

Contention simulations use seeds 42 through 46.

Baseline reuse and repeated worker labels mean the
comparison and request-pair counts must not be
interpreted as independent observations.

TCP registration-mode variants are retained for
factorial completeness, although TCP does not use
the modeled RDMA registration mechanism.

## 15. Evaluation metrics

Analytical metrics:

- Total communication latency
- Serialization latency
- CPU service demand
- Memory copy cost
- Registration cost
- Wire-equivalent bytes
- Packet count
- Wire efficiency
- Payload goodput

Simulation metrics:

- Mean response latency
- P50, P90, P95 and P99 response latency
- Queueing latency
- Network utilization
- Payload throughput
- Wire throughput
- Workload completion time
- Modeled CPU service equivalent cores

CPU service equivalent cores is a service-demand
estimate, not measured CPU utilization.

## 16. Matched comparison methodology

Every candidate protocol receives the same request
trace as its corresponding TCP baseline.

Comparisons retain:

- Identical request IDs
- Identical payload sizes
- Identical arrival timestamps
- Identical worker identifiers
- Identical network bandwidth
- Identical MTU

TCP baseline simulations are reused across RDMA
candidate protocols and registration modes.

Native completion windows measure workload completion
performance.

Common observation windows verify equal aggregate
payload throughput when equal payload volumes complete
within the same time window.

## 17. Statistical analysis

Results use descriptive statistics:

- Arithmetic mean
- Sample standard deviation across seeds
- Minimum and maximum
- Positive, negative and tied outcomes
- Undefined metric counts

Undefined percentage reductions are retained as null
rather than silently converted to zero.

No statistical significance or causal claims are made.

Pooled statistics weight individual recorded
configurations equally.

## 18. Verification

The verification pipeline checks:

- Configuration SHA256 fingerprint
- Exact analytical factorial inventories
- Analytical packetization and latency calculations
- KV-cache payload calculations
- Trace fingerprints
- Baseline and candidate inventories
- FIFO scheduling and timing conservation
- Payload and wire-byte conservation
- Latency distributions
- Matched request pairs
- Selected pooled statistical means
- Figure file inventory
- Artifact SHA256 fingerprints

Verification does not establish physical network
accuracy or independently validate every model assumption.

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

## 20. Research figures

- protocol_latency
- registration_sensitivity
- mtu_efficiency
- cache_precision
- contention_tail_latency
- cpu_service_demand

Each figure is exported in PNG and PDF format.

## 21. Limitations

E08 does not implement or measure:

- Physical RDMA hardware
- Actual RoCEv2 protocol execution
- InfiniBand verbs
- GPUDirect RDMA
- NIC-driven memory access
- TCP congestion control
- Priority Flow Control
- Explicit Congestion Notification
- Packet retransmission
- Packet-level routing
- Full-duplex directional scheduling
- Independent CPU-core contention
- Real GPU inference
- Model-quality effects of reduced precision

The analytical timing coefficients are not calibrated.

The shared network resource is a simplified abstraction.

## 22. Acceptance criteria

The pilot and full experiments are accepted only after:

1. Regression tests pass.
2. All planned configurations complete.
3. Factorial inventories match.
4. Analytical and simulation verification passes.
5. Artifact fingerprints are available.
6. Research results are reviewed against the raw records.
7. Findings and limitations are documented.

No numerical performance findings are accepted before
the experimental artifacts are generated and reviewed.

## 23. References

- RFC 9293: Transmission Control Protocol.
  https://www.rfc-editor.org/rfc/rfc9293

- RFC 768: User Datagram Protocol.
  https://www.rfc-editor.org/rfc/rfc768

- RFC 791: Internet Protocol.
  https://www.rfc-editor.org/rfc/rfc791

- RFC 5040: A Remote Direct Memory Access Protocol
  Specification.
  https://www.rfc-editor.org/rfc/rfc5040

- IEEE 802.3 Ethernet standards.

- InfiniBand Trade Association:
  InfiniBand Architecture and RoCE specifications.

These references provide protocol background.
The illustrative timing coefficients are not claimed
to originate from these standards.
