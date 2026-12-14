## E09 - Infrastructure Processor Offloading

### Experiment Classification

- Experiment ID: E09
- Development stage: 14
- Evidence type: Analytical and simulated
- Execution date: December 14, 2026
- Status: Full experiment completed
- Independent audit scope: Reports only for full experiment

### Execution Environment

| Parameter | Value |
|---|---|
| Processor | Intel Xeon 6975P-C |
| Logical CPUs | 4 |
| Python | 3.11.18 |
| Platform | Linux |
| Regression tests | 788 |
| Test failures | 0 |
| Test errors | 0 |
| Skipped tests | 0 |
| Regression duration | 7.459 seconds |

Execution commit:

    d108e33ed9fdb8ad6934a33fb747b133fa93258e

### Experimental Inventory

| Component | Pilot | Full |
|---|---:|---:|
| Analytical configurations | 12 | 96 |
| Baseline simulations | 8 | 5670 |
| Candidate simulations | 24 | 17010 |
| Matched comparisons | 24 | 17010 |
| Matched request pairs | 960 | 3402000 |
| Unique workload traces | 8 | 1080 |
| Simulation executions | 32 | 22680 |
| Total executions | 44 | 22776 |
| Research figure files | 16 | 16 |

The pilot and full experiment inventories matched
their respective planned configurations.

### Analytical Results

| Metric | Pilot | Full |
|---|---:|---:|
| Mean host service reduction | 79.37% | 90.11% |
| Mean amortized cost reduction | 7.67% | 12.23% |
| Maximum amortized cost reduction | 54.97% | 72.19% |
| Improved cost configurations | 8 | 62 |
| Regressed cost configurations | 4 | 34 |

Full analytical statistics:

- Mean host service reduction: 90.111393%.
- Maximum host service reduction: 99.997801%.
- Minimum host service reduction: 1.147409%.
- Mean amortized cost reduction: 12.228044%.
- Maximum amortized cost reduction: 72.187099%.
- Worst amortized cost improvement: -105.451842%.

All 96 analytical configurations reduced modeled
host CPU service demand.

However, 35.42% increased total amortized service
cost due to modeled offloading overhead.

### Full Policy Comparison

Positive values indicate improvements relative to
the matched host-only baseline.

| Metric | Full | Batched | Adaptive |
|---|---:|---:|---:|
| Host service reduction | 99.3156% | 99.3377% | 53.8337% |
| Mean response reduction | -379.5945% | -381.9308% | 20.0656% |
| P50 response reduction | -504.1080% | -507.4578% | 20.7170% |
| P95 response reduction | -295.5594% | -296.4544% | 18.5553% |
| P99 response reduction | -262.0625% | -262.7732% | 17.0514% |
| Queueing reduction | -2382.6083% | -2382.7650% | 15.0009% |
| Throughput improvement | -6.4774% | -6.4893% | 1.3103% |
| Host-copy reduction | 100% | 100% | 54.2068% |

The reported statistics are arithmetic means of
per-comparison percentage changes.

They are not percentages calculated from pooled
absolute request latencies.

### Mean Response Outcomes

| Policy | Improved | Regressed | Tied |
|---|---:|---:|---:|
| Full offload | 3297 | 2373 | 0 |
| Batched offload | 3240 | 2430 | 0 |
| Adaptive offload | 3716 | 64 | 1890 |
| Total | 10253 | 4867 | 1890 |

Adaptive mean response outcomes:

- Improved: 65.54%.
- Regressed: 1.13%.
- Tied: 33.33%.
- Improved or preserved: 98.87%.

These frequencies describe the evaluated design
matrix rather than probabilities of future
production-system performance.

### Adaptive Throughput Outcomes

| Outcome | Configurations |
|---|---:|
| Improved | 3779 |
| Regressed | 0 |
| Tied | 1891 |
| Total | 5670 |

Mean throughput improvement: 1.3103%.

Mean adaptive offload fraction: 42.8442%.

The adaptive policy selected no offloading in
1890 configurations.

This behavior demonstrates the importance of
retaining host execution as an available path.

### Best Mean Response Configuration

Comparison ID: C002277

| Parameter | Value |
|---|---|
| Policy | Adaptive offload |
| Resource profile | host_constrained |
| Host cores | 1 |
| DMA engines | 1 |
| IPU engines | 2 |
| DMA bandwidth | 400 Gbps |
| Network bandwidth | 400 Gbps |
| Precision | FP32 |
| Offered load | 1.2 |
| Distribution | Mixed |
| Seed | 45 |
| Requests | 200 |
| Offload fraction | 0.9 |

| Metric | Baseline | Candidate |
|---|---:|---:|
| Mean response (us) | 29515.5179 | 523.1031 |
| P95 response (us) | 56973.4199 | 1568.7735 |
| P99 response (us) | 58441.8991 | 1908.9661 |
| Host service (us) | 195863.1040 | 6502.8640 |
| Throughput (requests/s) | 999.8742 | 1408.1677 |

Observed improvements:

- Mean response: 98.227702%.
- P95 response: 97.246482%.
- P99 response: 96.733566%.
- Host service: 96.679893%.
- Host-copy bytes: 97.222222%.
- Throughput: 40.834485%.

The configuration represents a selected maximum
rather than typical system performance.

### Worst Mean Response Configuration

Comparison ID: C008015

| Parameter | Value |
|---|---|
| Policy | Batched offload |
| Resource profile | host_rich |
| Host cores | 8 |
| DMA engines | 1 |
| IPU engines | 2 |
| DMA bandwidth | 50 Gbps |
| Network bandwidth | 400 Gbps |
| Precision | FP16 |
| Offered load | 0.9 |
| Distribution | Uniform |
| Seed | 43 |

| Metric | Baseline | Candidate |
|---|---:|---:|
| Mean response (us) | 958.5605 | 78966.6431 |
| Host service (us) | 147851.0003 | 1025.0000 |
| Throughput (requests/s) | 3595.4532 | 988.5529 |

Observed outcomes:

- Host service reduction: 99.306734%.
- Mean response increase: 8138.045098%.
- Throughput reduction: 72.505473%.
- DMA utilization: 99.505543%.
- IPU utilization: 4.006575%.

The recorded utilization and queueing results are
consistent with DMA becoming the dominant bottleneck.

### Batching Analysis

Mean host service reduction:

- Full offload: 99.3156%.
- Batched offload: 99.3377%.

Additional reduction from batching:

- Approximately 0.0221 percentage points.

The configured batch timeout was 25 microseconds.

The full reports indicate limited amortization
benefits under the selected workloads.

The complete full batch membership distribution
was not independently available for inspection.

Therefore, the experiment does not establish
general batching effectiveness.

### Research Interpretation

The results support the following conditional
engineering observations:

1. Offloading can substantially reduce modeled
   host CPU service demand.

2. Host CPU service reductions do not guarantee
   lower response latency.

3. DMA capacity can become a dominant bottleneck.

4. Adaptive path selection can avoid many
   unfavorable offloading configurations.

5. Fixed batching policies can introduce delay
   without sufficient amortization benefits.

6. Broad sensitivity studies can expose regressions
   not observed in small pilot experiments.

### Statistical Limitations

The experiment uses five seeds in the full matrix.

Baseline executions and workload traces are reused.

The 3402000 matched request pairs are not independent
statistical observations.

No hypothesis significance tests or confidence
intervals are claimed.

The model uses illustrative service coefficients
rather than measured hardware parameters.

### Verification and Audit

The workflow reported successful verification of:

- Analytical calculations.
- Experimental factorial inventories.
- Matched workloads.
- Resource service accounting.
- Resource operation ordering.
- Batch completion constraints.
- Latency distributions.
- Throughput calculations.
- Selected statistical results.
- Artifact fingerprints.

Independent full-experiment review was limited to
the uploaded reports archive.

The complete raw-data archive was unavailable.

The independent review does not constitute a
complete replay of the simulator or verification
of every raw resource operation.

### Conclusion

Adaptive infrastructure offloading provided the
strongest average response latency and throughput
improvements among the evaluated candidate policies.

Unconditional offloading achieved greater host
CPU service savings but exhibited substantial
system-level regressions in selected configurations.

The experiment motivates resource-aware scheduling
that considers host capacity, DMA availability,
device processing and network contention jointly.

All conclusions remain conditional on the
implemented analytical and simulation assumptions.
