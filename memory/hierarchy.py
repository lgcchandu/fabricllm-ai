"""E04: Capacity-aware heterogeneous KV-cache simulation."""

from collections import Counter

from memory.tier_model import (
    CacheBlock,
    MemoryTier,
    default_tier_specs,
)

from memory.migration_cost import MigrationCostModel


class MemoryHierarchy:
    """Simulate allocation, access and inter-tier migration.

    All performance costs are analytical estimates.
    No physical memory transfers are performed.
    """

    def __init__(
        self,
        tier_specs=None,
        policy="lru",
        promotion_threshold=3,
        enable_promotion=True,
        cost_model=None,
    ):
        if policy not in ("fifo", "lru", "lfu"):
            raise ValueError("Unsupported eviction policy.")

        if (
            type(promotion_threshold) is not int
            or promotion_threshold <= 0
        ):
            raise ValueError("Invalid promotion threshold.")

        specs = (
            default_tier_specs()
            if tier_specs is None
            else list(tier_specs)
        )

        if not specs:
            raise ValueError("At least one tier required.")

        names = [spec.name for spec in specs]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate tier names.")

        self.tiers = [
            MemoryTier(spec)
            for spec in specs
        ]

        self.policy = policy
        self.promotion_threshold = promotion_threshold
        self.enable_promotion = enable_promotion

        self.cost_model = (
            MigrationCostModel()
            if cost_model is None
            else cost_model
        )

        self.locations = {}
        self.clock = 0
        self.counters = Counter()
        self.tier_hits = Counter()

        self.access_latency_ns = 0.0
        self.migration_latency_ns = 0.0

        self.migration_bytes = 0
        self.events = []

        self.peak_usage = {
            tier.spec.name: 0
            for tier in self.tiers
        }

    def _tick(self):
        self.clock += 1
        return self.clock

    def _update_peak_usage(self):
        for tier in self.tiers:
            name = tier.spec.name

            self.peak_usage[name] = max(
                self.peak_usage[name],
                tier.used_bytes,
            )

    def _record_event(self, event_type, **details):
        self.events.append({
            "timestamp": self.clock,
            "event_type": event_type,
            "measurement_type": "simulated",
            **details,
        })

    def _insert(self, block, tier_index):
        if block.block_id in self.locations:
            raise ValueError("Block already resident.")

        tier = self.tiers[tier_index]

        tier.insert(block)

        self.locations[block.block_id] = tier_index

        self._update_peak_usage()

    def _move(self, block_id, destination_index, reason):
        source_index = self.locations[block_id]

        if source_index == destination_index:
            raise ValueError("Invalid same-tier migration.")

        source = self.tiers[source_index]
        destination = self.tiers[destination_index]

        block = source.get(block_id)

        if not destination.can_fit(block.size_bytes):
            raise MemoryError(
                "Migration destination lacks capacity."
            )

        # Estimate cost before changing ownership.
        cost = self.cost_model.estimate(
            source.spec,
            destination.spec,
            block.size_bytes,
        )

        source.remove(block_id)

        try:
            destination.insert(block)

        except Exception:
            source.insert(block)
            raise

        self.locations[block_id] = destination_index

        self.counters["migrations"] += 1

        if reason == "promotion":
            self.counters["promotions"] += 1

        elif reason == "demotion":
            self.counters["demotions"] += 1

        self.migration_bytes += block.size_bytes

        self.migration_latency_ns += (
            cost["total_latency_ns"]
        )

        self._record_event(
            "migration",
            block_id=block_id,
            reason=reason,
            **cost,
        )

        self._update_peak_usage()

    def _evict(self, block_id):
        """Remove a block from the simulated hierarchy."""

        tier_index = self.locations[block_id]
        tier = self.tiers[tier_index]

        block = tier.remove(block_id)

        del self.locations[block_id]

        self.counters["evictions"] += 1
        self.counters["evicted_bytes"] += block.size_bytes

        self._record_event(
            "eviction",
            block_id=block_id,
            source=tier.spec.name,
            size_bytes=block.size_bytes,
        )

    def _make_space(
        self,
        tier_index,
        required_bytes,
        allow_eviction=True,
    ):
        """Create space by demoting or evicting blocks."""

        tier = self.tiers[tier_index]

        if required_bytes > tier.spec.capacity_bytes:
            return False

        if tier.can_fit(required_bytes):
            return True

        if not allow_eviction:
            return False

        while not tier.can_fit(required_bytes):
            if not tier.blocks:
                return False

            victim = tier.choose_victim(
                self.policy
            )

            moved = False

            for destination_index in range(
                tier_index + 1,
                len(self.tiers),
            ):
                destination = self.tiers[
                    destination_index
                ]

                if (
                    victim.size_bytes
                    > destination.spec.capacity_bytes
                ):
                    continue

                if self._make_space(
                    destination_index,
                    victim.size_bytes,
                    allow_eviction=True,
                ):
                    self._move(
                        victim.block_id,
                        destination_index,
                        reason="demotion",
                    )

                    moved = True
                    break

            if not moved:
                self._evict(victim.block_id)

        return True

    def allocate(
        self,
        block_id,
        request_id,
        size_bytes,
        precision="float32",
    ):
        if block_id in self.locations:
            raise ValueError("Duplicate block allocation.")

        timestamp = self._tick()

        block = CacheBlock(
            block_id=block_id,
            request_id=request_id,
            size_bytes=size_bytes,
            precision=precision,
            created_at=timestamp,
            last_access=timestamp,
        )

        self.counters["allocation_attempts"] += 1

        # Choose the fastest tier capable of
        # holding this entire block.
        for index, tier in enumerate(self.tiers):
            if size_bytes > tier.spec.capacity_bytes:
                continue

            if self._make_space(
                index,
                size_bytes,
                allow_eviction=True,
            ):
                self._insert(block, index)

                self.counters["allocations"] += 1

                self._record_event(
                    "allocation",
                    block_id=block_id,
                    tier=tier.spec.name,
                    size_bytes=size_bytes,
                    precision=precision,
                )

                self.validate()

                return tier.spec.name

        self.counters["allocation_failures"] += 1

        self._record_event(
            "allocation_failure",
            block_id=block_id,
            size_bytes=size_bytes,
        )

        return None

    def _try_promote(self, block_id):
        if not self.enable_promotion:
            return False

        source_index = self.locations[block_id]

        if source_index == 0:
            return False

        block = self.tiers[source_index].get(
            block_id
        )

        if (
            block.access_count
            < self.promotion_threshold
        ):
            return False

        # Conservative promotion:
        # only promote into currently free capacity.
        # This avoids eviction cascades on every access.
        for destination_index in range(source_index):
            destination = self.tiers[
                destination_index
            ]

            if destination.can_fit(block.size_bytes):
                self._move(
                    block_id,
                    destination_index,
                    reason="promotion",
                )

                return True

        return False

    def access(self, block_id, size_bytes=None):
        """Access an existing block or report a cache miss."""

        timestamp = self._tick()

        self.counters["accesses"] += 1

        if block_id not in self.locations:
            self.counters["misses"] += 1

            self._record_event(
                "miss",
                block_id=block_id,
            )

            return {
                "hit": False,
                "tier": None,
                "latency_ns": None,
                "promoted": False,
            }

        index = self.locations[block_id]
        tier = self.tiers[index]
        block = tier.get(block_id)

        access_size = (
            block.size_bytes
            if size_bytes is None
            else size_bytes
        )

        if (
            type(access_size) is not int
            or not 0 < access_size <= block.size_bytes
        ):
            self.counters["accesses"] -= 1

            raise ValueError("Invalid block access size.")

        block.touch(timestamp)

        latency = tier.spec.access_time_ns(
            access_size
        )

        self.counters["hits"] += 1
        self.tier_hits[tier.spec.name] += 1

        self.access_latency_ns += latency

        self._record_event(
            "hit",
            block_id=block_id,
            tier=tier.spec.name,
            access_bytes=access_size,
            latency_ns=latency,
        )

        promoted = self._try_promote(block_id)

        self.validate()

        return {
            "hit": True,
            "tier": tier.spec.name,
            "latency_ns": latency,
            "promoted": promoted,
        }

    def release(self, block_id):
        """Release a completed request's cache block."""

        if block_id not in self.locations:
            return False

        self._tick()

        index = self.locations.pop(block_id)
        tier = self.tiers[index]

        block = tier.remove(block_id)

        self.counters["releases"] += 1

        self._record_event(
            "release",
            block_id=block_id,
            tier=tier.spec.name,
            size_bytes=block.size_bytes,
        )

        self.validate()

        return True

    def validate(self):
        """Check capacity and unique ownership invariants."""

        observed = {}

        for index, tier in enumerate(self.tiers):
            tier.validate()

            for block_id in tier.blocks:
                if block_id in observed:
                    raise RuntimeError(
                        "Block exists in multiple tiers."
                    )

                observed[block_id] = index

        if observed != self.locations:
            raise RuntimeError(
                "Global block ownership mismatch."
            )

        if self.counters["accesses"] != (
            self.counters["hits"]
            + self.counters["misses"]
        ):
            raise RuntimeError(
                "Access accounting mismatch."
            )

        if self.counters["migrations"] != (
            self.counters["promotions"]
            + self.counters["demotions"]
        ):
            raise RuntimeError(
                "Migration accounting mismatch."
            )

        if len(self.locations) != (
            self.counters["allocations"]
            - self.counters["evictions"]
            - self.counters["releases"]
        ):
            raise RuntimeError(
                "Resident block accounting mismatch."
            )

        return True

    def summary(self):
        self.validate()

        accesses = self.counters["accesses"]
        hits = self.counters["hits"]

        counters = {
            name: self.counters[name]
            for name in (
                "accesses",
                "hits",
                "misses",
                "allocation_attempts",
                "allocations",
                "allocation_failures",
                "migrations",
                "promotions",
                "demotions",
                "evictions",
                "evicted_bytes",
                "releases",
            )
        }

        return {
            "experiment_id": "E04",
            "measurement_type": "simulated",
            "policy": self.policy,
            "promotion_enabled": self.enable_promotion,
            "promotion_threshold": (
                self.promotion_threshold
            ),
            **counters,
            "hit_rate_percent": (
                100.0 * hits / accesses
                if accesses else 0.0
            ),
            "tier_hits": {
                tier.spec.name:
                    self.tier_hits[tier.spec.name]
                for tier in self.tiers
            },
            "resident_blocks": len(self.locations),
            "resident_bytes": sum(
                tier.used_bytes
                for tier in self.tiers
            ),
            "migration_bytes": self.migration_bytes,
            "modeled_access_latency_ns": (
                self.access_latency_ns
            ),
            "modeled_migration_latency_ns": (
                self.migration_latency_ns
            ),
            "modeled_total_service_ns": (
                self.access_latency_ns
                + self.migration_latency_ns
            ),
            "mean_hit_latency_ns": (
                self.access_latency_ns / hits
                if hits else None
            ),
            "tiers": [
                {
                    **tier.snapshot(),
                    "peak_used_bytes": (
                        self.peak_usage[tier.spec.name]
                    ),
                }
                for tier in self.tiers
            ],
            "invariants_valid": True,
        }
