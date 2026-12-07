"""Correctness and regression tests for E04."""

import pytest

from memory.tier_model import (
    MiB,
    GiB,
    TierSpec,
    CacheBlock,
    MemoryTier,
    default_tier_specs,
    kv_cache_bytes,
)
from memory.migration_cost import (
    LinkSpec,
    MigrationCostModel,
)
from memory.hierarchy import MemoryHierarchy
from workloads.memory_workload import (
    generate_memory_workload,
)
from memory.benchmark_hierarchy import (
    build_matrix,
    recovery_cost_ns,
    run_simulation,
)
from evaluation.hierarchy_metrics import (
    validate_record,
    summarize_hierarchy,
)


def make_block(
    name="a",
    size=MiB,
    timestamp=1,
):
    return CacheBlock(
        block_id=name,
        request_id=f"request_{name}",
        size_bytes=size,
        precision="float32",
        created_at=timestamp,
        last_access=timestamp,
    )


def small_specs():
    return [
        TierSpec("sram", 2 * MiB, 1000, 5),
        TierSpec("hbm", 4 * MiB, 500, 100),
    ]


def test_fp32_cache_size():
    assert kv_cache_bytes(512, 4) == 48 * MiB


def test_fp16_cache_size():
    assert kv_cache_bytes(
        512,
        4,
        precision="float16",
    ) == 24 * MiB


@pytest.mark.parametrize(
    "length",
    [0, -1, 1.5, True],
)
def test_invalid_cache_dimensions(length):
    with pytest.raises(ValueError):
        kv_cache_bytes(length)


def test_invalid_precision():
    with pytest.raises(ValueError):
        kv_cache_bytes(32, precision="int4")


def test_tier_capacity():
    tier = MemoryTier(small_specs()[0])

    tier.insert(make_block("a"))

    assert tier.used_bytes == MiB
    assert tier.free_bytes == MiB
    assert tier.utilization_percent == 50
    assert tier.validate()


def test_capacity_overflow():
    tier = MemoryTier(small_specs()[0])

    with pytest.raises(MemoryError):
        tier.insert(make_block(size=3 * MiB))


def test_duplicate_block():
    tier = MemoryTier(small_specs()[0])
    tier.insert(make_block())

    with pytest.raises(ValueError):
        tier.insert(make_block())


def test_remove_block():
    tier = MemoryTier(small_specs()[0])
    tier.insert(make_block())

    tier.remove("a")

    assert tier.used_bytes == 0
    assert tier.validate()


def test_access_time():
    spec = TierSpec("test", GiB, 1, 100)

    assert spec.access_time_ns(GiB) == (
        1e9 + 100
    )


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("fifo", "a"),
        ("lru", "b"),
        ("lfu", "c"),
    ],
)
def test_victim_selection(policy, expected):
    tier = MemoryTier(
        TierSpec("test", 4 * MiB, 100, 10)
    )

    a = make_block("a", timestamp=1)
    b = make_block("b", timestamp=2)
    c = make_block("c", timestamp=3)

    a.touch(9)
    a.touch(10)

    b.touch(4)

    c.last_access = 8

    for block in (a, b, c):
        tier.insert(block)

    assert tier.choose_victim(
        policy
    ).block_id == expected


def test_migration_bottleneck():
    source = TierSpec("a", GiB, 100, 10)
    destination = TierSpec("b", GiB, 50, 20)

    model = MigrationCostModel({
        ("a", "b"): LinkSpec("link", 25, 30)
    })

    result = model.estimate(
        source,
        destination,
        GiB,
    )

    assert result[
        "effective_bandwidth_gib_per_second"
    ] == 25

    assert result["total_latency_ns"] == (
        1e9 / 25 + 60
    )


def test_symmetric_link():
    model = MigrationCostModel()

    assert model.get_link(
        "sram", "hbm"
    ) == model.get_link(
        "hbm", "sram"
    )


def test_fastest_feasible_allocation():
    hierarchy = MemoryHierarchy(
        tier_specs=small_specs()
    )

    assert hierarchy.allocate(
        "a", "request_a", MiB
    ) == "sram"

    assert hierarchy.allocate(
        "b", "request_b", 3 * MiB
    ) == "hbm"


def test_demotion():
    hierarchy = MemoryHierarchy(
        tier_specs=small_specs()
    )

    for name in ("a", "b", "c"):
        hierarchy.allocate(
            name, name, MiB
        )

    assert hierarchy.locations["a"] == 1

    assert hierarchy.counters[
        "demotions"
    ] == 1

    assert hierarchy.validate()


def test_terminal_eviction():
    hierarchy = MemoryHierarchy(
        tier_specs=[
            TierSpec("sram", MiB, 100, 10)
        ]
    )

    hierarchy.allocate("a", "a", MiB)
    hierarchy.allocate("b", "b", MiB)

    assert "a" not in hierarchy.locations

    assert hierarchy.counters[
        "evictions"
    ] == 1

    assert hierarchy.validate()


def test_oversized_block():
    hierarchy = MemoryHierarchy(
        tier_specs=small_specs()
    )

    assert hierarchy.allocate(
        "a", "a", 5 * MiB
    ) is None

    assert hierarchy.counters[
        "allocation_failures"
    ] == 1


def test_hit_and_miss():
    hierarchy = MemoryHierarchy(
        tier_specs=small_specs()
    )

    hierarchy.allocate("a", "a", MiB)

    assert hierarchy.access("a")["hit"]
    assert not hierarchy.access("b")["hit"]

    summary = hierarchy.summary()

    assert summary["hit_rate_percent"] == 50


def test_promotion_into_free_capacity():
    hierarchy = MemoryHierarchy(
        tier_specs=small_specs(),
        promotion_threshold=2,
    )

    for name in ("a", "b", "c"):
        hierarchy.allocate(name, name, MiB)

    hierarchy.release("b")

    hierarchy.access("a")
    result = hierarchy.access("a")

    assert result["promoted"]
    assert hierarchy.locations["a"] == 0

    assert hierarchy.validate()


def test_promotion_disabled():
    hierarchy = MemoryHierarchy(
        tier_specs=small_specs(),
        promotion_threshold=1,
        enable_promotion=False,
    )

    for name in ("a", "b", "c"):
        hierarchy.allocate(name, name, MiB)

    hierarchy.release("b")

    result = hierarchy.access("a")

    assert not result["promoted"]
    assert hierarchy.locations["a"] == 1


def test_release():
    hierarchy = MemoryHierarchy(
        tier_specs=small_specs()
    )

    hierarchy.allocate("a", "a", MiB)

    assert hierarchy.release("a")
    assert not hierarchy.release("a")
    assert hierarchy.validate()


@pytest.mark.parametrize(
    "distribution",
    ["uniform", "zipf", "bursty"],
)
def test_deterministic_workload(distribution):
    arguments = {
        "reference_capacity_bytes": 128 * MiB,
        "distribution": distribution,
        "access_count": 100,
        "seed": 42,
    }

    first = generate_memory_workload(**arguments)
    second = generate_memory_workload(**arguments)

    assert first == second


def test_precision_matched_trace():
    arguments = {
        "reference_capacity_bytes": 128 * MiB,
        "access_count": 100,
        "seed": 42,
    }

    fp32 = generate_memory_workload(
        **arguments,
        precision="float32",
    )

    fp16 = generate_memory_workload(
        **arguments,
        precision="float16",
    )

    assert fp32.trace_sha256() == (
        fp16.trace_sha256()
    )

    assert fp32.total_logical_bytes == (
        2 * fp16.total_logical_bytes
    )


def test_recovery_cost():
    assert recovery_cost_ns(2 * MiB) > (
        recovery_cost_ns(MiB)
    )


def test_pilot_matrix():
    matrix, accesses = build_matrix(True)

    assert len(matrix) == 24
    assert len(set(matrix)) == 24
    assert accesses == 500


def test_full_matrix():
    matrix, accesses = build_matrix(False)

    assert len(matrix) == 360
    assert len(set(matrix)) == 360
    assert accesses == 2000


def test_default_capacity():
    assert sum(
        spec.capacity_bytes
        for spec in default_tier_specs()
    ) == 2696 * MiB


@pytest.mark.parametrize(
    "policy",
    ["fifo", "lru", "lfu"],
)
def test_integrated_simulation(policy):
    record = run_simulation(
        policy=policy,
        precision="float16",
        pressure=0.5,
        distribution="zipf",
        seed=42,
        access_count=50,
    )

    assert validate_record(record)
    assert record["accesses"] == 50
    assert record["misses"] > 0

    assert record["recovered_misses"] == (
        record["misses"]
    )


def test_summary_matched_precision():
    arguments = {
        "policy": "lru",
        "pressure": 0.5,
        "distribution": "uniform",
        "seed": 42,
        "access_count": 50,
    }

    records = [
        run_simulation(
            **arguments,
            precision=precision,
        )
        for precision in ("float32", "float16")
    ]

    summary = summarize_hierarchy(records)

    assert summary["completed_runs"] == 2
    assert summary["total_accesses"] == 100
    assert summary["matched_workload_traces"]

    assert len(
        summary["precision_comparisons"]
    ) == 1


def test_duplicate_simulation_rejected():
    record = run_simulation(
        policy="lru",
        precision="float32",
        pressure=0.5,
        distribution="uniform",
        seed=42,
        access_count=10,
    )

    with pytest.raises(ValueError):
        summarize_hierarchy([record, record])
