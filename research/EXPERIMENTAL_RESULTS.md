## E06 — Disaggregated Prefill and Decode Inference

### Experimental Status

- Status: Completed
- Execution date: December 12, 2026
- Measurement type: Discrete-event simulation
- Source commit: 920f385a613576c8c92c9a8abfd7d773a59bdc78
- Regression tests: 564 passed
- Failures, errors and skipped tests: 0
- Artifact integrity: 960 SHA-256 fingerprints verified

### Experimental Scale

The full factorial experiment evaluated:

- 810 matched architectural comparisons
- 1,080 inference engine executions
- 270 colocated baseline executions
- 810 disaggregated candidate executions
- 135 synthetic workload traces
- 162,000 matched request pairs
- 162 experimental configurations
- Five random seeds
- Three compute worker counts: 4, 8 and 16
- Three prefill/decode allocations
- FP32 and FP16 KV-cache representations
- Three offered-load levels
- Uniform, mixed and bursty workload distributions

### Research Methodology

Colocated inference served as the fixed baseline.
Both architectures received identical request traces,
model specifications, compute timing assumptions,
precision settings and total compute worker counts.

Performance comparisons included time to first token
(TTFT), time per output token (TPOT), inter-token
latency, end-to-end latency, throughput, SLO
attainment, goodput and communication overhead.

Positive percentage improvements favor disaggregated
inference. Negative values indicate regressions.

### Experimental Results

| Metric | 25% Prefill | 50% Prefill | 75% Prefill |
|---|---:|---:|---:|
| Mean TTFT improvement | 9.75% | 55.42% | 56.92% |
| P95 TTFT improvement | 13.49% | 55.06% | 55.88% |
| Mean TPOT improvement | -252.86% | -1291.60% | -5690.99% |
| P95 E2E improvement | -25.78% | -201.19% | -1246.89% |
| Request throughput improvement | -3.60% | -20.10% | -54.37% |
| Modeled standard goodput improvement | -39.02% | -70.96% | -96.81% |

Each allocation represents 270 matched comparisons.
Values are arithmetic means of per-comparison
percentage improvements.

### Principal Findings

1. Mean TTFT improved in 668 of 810 comparisons
   (82.47%), using a numerical tolerance of 1e-9
   percentage points.

2. The average mean TTFT improvement across all
   comparisons was 40.70%.

3. The maximum observed mean TTFT improvement
   was 97.38%.

4. Mean TPOT and P95 end-to-end latency regressed
   in all 810 comparisons.

5. Request throughput improved in two comparisons
   and regressed in 808 comparisons.

6. Modeled standard SLO goodput regressed in all
   810 comparisons.

7. Increasing prefill allocation improved first-token
   latency on average but substantially increased
   decode latency and throughput penalties.

### Communication Precision Analysis

Mean total modeled handoff latency per 200-request
trace:

- FP32: 17.810237 ms
- FP16: 8.940044 ms

FP16 reduced modeled communication latency by
approximately 49.80%.

The corresponding pilot experiment recorded an
approximately 49.82% reduction.

Communication savings did not eliminate the observed
decode latency regressions.

### Offered-Load Sensitivity

| Offered Load | Mean TTFT Improvement | Throughput Improvement |
|---|---:|---:|
| 0.5 | 10.49% | -12.03% |
| 0.9 | 44.44% | -30.20% |
| 1.2 | 67.16% | -35.83% |

Higher offered loads produced greater average TTFT
improvements alongside larger throughput penalties.

### Research Interpretation

The results demonstrate a trade-off between first-token
responsiveness and subsequent generation performance
under the modeled static resource allocations.

The observations are consistent with decode resource
contention, but do not independently establish a causal
bottleneck mechanism.

Improving communication efficiency alone was
insufficient to resolve the observed performance
regressions.

### Limitations

- Synthetic request workloads
- Illustrative compute timing assumptions
- Static prefill/decode worker allocations
- No physical GPU execution
- No continuous batching
- No token-level preemption
- No modeled KV-cache capacity constraints
- Experimental rather than production-calibrated SLOs
- Descriptive statistics without significance testing
- Shared traces across related configurations

The results must not be interpreted as evidence that
production disaggregated inference systems generally
perform worse than colocated systems.

### Reproduction

Pilot:

```bash
python -m experiments.run_e06 \
  --mode pilot \
  --output-dir results/e06-pilot

python -m experiments.analyze_e06 \
  --output-dir results/e06-pilot

python -m experiments.verify_e06 \
  --output-dir results/e06-pilot
```

Full:

```bash
python -m experiments.run_e06 \
  --mode full \
  --output-dir results/e06-full

python -m experiments.analyze_e06 \
  --output-dir results/e06-full

python -m experiments.verify_e06 \
  --output-dir results/e06-full
```

Automated execution is available through the
Research - Disaggregated Inference GitHub Actions
workflow.

### Research Conclusion

Under the evaluated simulation assumptions,
disaggregated inference improved first-token latency
in most comparisons while introducing substantial
subsequent generation latency and goodput penalties.

These findings motivate further investigation into
adaptive resource allocation, scheduling policies,
communication efficiency and workload-aware inference
orchestration.
