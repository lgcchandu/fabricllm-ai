## E09 - Infrastructure Processor Offloading

### Research Objective

Investigate the performance trade-offs associated with
moving infrastructure processing from host CPUs to
modeled infrastructure processing units (IPUs).

The experiment implements independent resource pools
for host CPU cores, DMA engines, infrastructure
processors and a shared network link.

### Execution Policies

- Host-only execution
- Full infrastructure offloading
- Batched infrastructure offloading
- Adaptive infrastructure offloading

### Experimental Coverage

| Component | Full Experiment |
|---|---:|
| Analytical configurations | 96 |
| Host baseline simulations | 5,670 |
| Candidate simulations | 17,010 |
| Matched comparisons | 17,010 |
| Matched request pairs | 3,402,000 |
| Unique workload traces | 1,080 |
| Total simulation executions | 22,680 |
| Total experimental executions | 22,776 |
| Regression tests passed | 788 |
| Research figure files | 16 |

### Analytical Findings

- Maximum modeled host service reduction: 99.9978%.
- Maximum amortized service cost reduction: 72.19%.
- Mean host service reduction: 90.11%.
- Mean amortized service cost reduction: 12.23%.
- Total service cost improved in 62 of 96 configurations.
- Total service cost regressed in 34 configurations.

### Simulation Findings

Positive percentages indicate improvements.
Negative percentages indicate regressions.

| Metric | Full Offload | Batched | Adaptive |
|---|---:|---:|---:|
| Host service reduction | 99.32% | 99.34% | 53.83% |
| Mean response reduction | -379.59% | -381.93% | 20.07% |
| P50 latency reduction | -504.11% | -507.46% | 20.72% |
| P95 latency reduction | -295.56% | -296.45% | 18.56% |
| P99 latency reduction | -262.06% | -262.77% | 17.05% |
| Throughput improvement | -6.48% | -6.49% | 1.31% |

Adaptive offloading improved or preserved mean response
latency in 98.87% of its evaluated configurations.

The strongest adaptive configuration achieved:

- 98.23% lower simulated mean response latency.
- 97.25% lower simulated P95 response latency.
- 96.68% lower modeled host CPU service demand.
- 40.83% higher simulated request throughput.

### Negative Findings

Unconditional offloading can move the primary
performance bottleneck from host CPU processing
to DMA transfer capacity.

The worst batched configuration reduced modeled
host CPU service demand by 99.31% but increased
mean response latency by 8,138.05%.

Batching produced limited additional host service
savings under the selected workload and timeout.

These findings demonstrate that host CPU savings
alone are insufficient to establish system-level
performance improvements.

### Verification

- 788 regression tests passed.
- Zero failures, errors or skipped tests.
- Exact experimental inventory verified by workflow.
- SHA-256 artifact manifest generated.
- Reports independently reviewed.

The full raw-data archive was unavailable for
independent inspection. Full raw-data integrity
and batch membership were not independently audited.

All E09 performance results are analytical or
simulated rather than physical IPU/DPU measurements.

### Reproduction

Run the pilot:

    python -m experiments.run_e09 --mode pilot --output-dir results/e09-pilot

    python -m experiments.analyze_e09 --output-dir results/e09-pilot

    python -m experiments.verify_e09 --output-dir results/e09-pilot

Run the full experiment:

    python -m experiments.run_e09 --mode full --output-dir results/e09-full

    python -m experiments.analyze_e09 --output-dir results/e09-full

    python -m experiments.verify_e09 --output-dir results/e09-full

GitHub Actions workflow:

    .github/workflows/research-offload.yml

Detailed methodology:

[Infrastructure Processor Offloading](research/E09_INFRASTRUCTURE_OFFLOAD.md)

---

## Cumulative Research Evidence - Stage 14

| Evidence Type | Executions |
|---|---:|
| Measured benchmarks | 535 |
| Simulated executions | 37,080 |
| Analytical configurations | 3,080 |
| Total | 40,695 |

Latest regression suite: 788 passing tests.

The cumulative inventory includes repeated baseline
executions and reused workload traces.

These counts must not be interpreted as independent
statistical observations.

Development progress: 14 of 26 stages (53.85%)
after completion of Stage 14 documentation.
