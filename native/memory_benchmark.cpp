/**
 * FabricLLM AI
 * E03 - Native memory performance characterization.
 *
 * C++17 / Linux / GCC or Clang.
 *
 * Measures effective application-level bandwidth
 * and dependent random-access latency.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

constexpr std::size_t KiB = 1024;
constexpr std::size_t MiB = 1024 * KiB;

volatile std::uint64_t result_sink = 0;

struct Measurement {
    std::string operation;
    std::size_t working_set_bytes;
    unsigned int threads;
    std::size_t iterations;
    std::uint64_t bytes_processed;
    std::uint64_t accesses;
    double elapsed_seconds;
    double bandwidth_gib_per_second;
    double latency_ns;
    std::uint64_t checksum;
};

// GCC/Clang compiler barrier prevents elimination
// of repeated memory operations.
inline void memory_barrier(const void* pointer) {
    asm volatile(
        ""
        :
        : "g"(pointer)
        : "memory"
    );
}

double seconds_since(
    const Clock::time_point& start
) {
    return std::chrono::duration<double>(
        Clock::now() - start
    ).count();
}

std::size_t choose_iterations(
    std::size_t bytes
) {
    constexpr std::size_t target = 256 * MiB;

    return std::max<std::size_t>(
        4,
        std::min<std::size_t>(
            16384,
            target / bytes
        )
    );
}

void validate_parameters(
    std::size_t bytes,
    unsigned int threads
) {
    if (bytes < 1024 || bytes > 512 * MiB) {
        throw std::invalid_argument(
            "Working set outside supported range."
        );
    }

    if (threads == 0 || threads > 16) {
        throw std::invalid_argument(
            "Invalid thread count."
        );
    }

    if (
        bytes % (
            sizeof(std::uint64_t) * threads
        ) != 0
    ) {
        throw std::invalid_argument(
            "Working set must divide evenly."
        );
    }
}

Measurement benchmark_bandwidth(
    const std::string& operation,
    std::size_t bytes,
    unsigned int thread_count
) {
    validate_parameters(bytes, thread_count);

    if (
        operation != "read"
        && operation != "write"
        && operation != "copy"
    ) {
        throw std::invalid_argument(
            "Unsupported bandwidth operation."
        );
    }

    const std::size_t elements =
        bytes / sizeof(std::uint64_t);

    const std::size_t iterations =
        choose_iterations(bytes);

    std::vector<std::uint64_t> source(elements);

    std::vector<std::uint64_t> destination(
        operation == "copy" ? elements : 0
    );

    // Initialize outside the timed region.
    for (std::size_t i = 0; i < elements; ++i) {
        source[i] = static_cast<std::uint64_t>(
            i * 17ULL + 1ULL
        );
    }

    std::vector<std::uint64_t> checksums(
        thread_count, 0
    );

    std::vector<std::thread> workers;

    std::atomic<unsigned int> ready{0};
    std::atomic<unsigned int> finished{0};
    std::atomic<bool> start_flag{false};

    const std::size_t chunk =
        elements / thread_count;

    workers.reserve(thread_count);

    for (
        unsigned int tid = 0;
        tid < thread_count;
        ++tid
    ) {
        workers.emplace_back([&, tid]() {
            const std::size_t begin =
                tid * chunk;

            const std::size_t end =
                begin + chunk;

            std::uint64_t local_sum = 0;

            ready.fetch_add(
                1,
                std::memory_order_release
            );

            while (
                !start_flag.load(
                    std::memory_order_acquire
                )
            ) {
                std::this_thread::yield();
            }

            if (operation == "read") {
                for (
                    std::size_t r = 0;
                    r < iterations;
                    ++r
                ) {
                    memory_barrier(source.data());

                    for (
                        std::size_t i = begin;
                        i < end;
                        ++i
                    ) {
                        local_sum += source[i];
                    }
                }
            }

            else if (operation == "write") {
                for (
                    std::size_t r = 0;
                    r < iterations;
                    ++r
                ) {
                    for (
                        std::size_t i = begin;
                        i < end;
                        ++i
                    ) {
                        source[i] =
                            static_cast<std::uint64_t>(
                                i + r + 1
                            );
                    }

                    memory_barrier(source.data());
                }

                local_sum =
                    source[begin] + source[end - 1];
            }

            else {
                for (
                    std::size_t r = 0;
                    r < iterations;
                    ++r
                ) {
                    std::memcpy(
                        destination.data() + begin,
                        source.data() + begin,
                        chunk * sizeof(std::uint64_t)
                    );

                    memory_barrier(
                        destination.data()
                    );
                }

                local_sum =
                    destination[begin]
                    + destination[end - 1];
            }

            checksums[tid] = local_sum;

            finished.fetch_add(
                1,
                std::memory_order_release
            );
        });
    }

    while (
        ready.load(std::memory_order_acquire)
        != thread_count
    ) {
        std::this_thread::yield();
    }

    const auto start = Clock::now();

    start_flag.store(
        true,
        std::memory_order_release
    );

    while (
        finished.load(std::memory_order_acquire)
        != thread_count
    ) {
        std::this_thread::yield();
    }

    const double elapsed = seconds_since(start);

    for (auto& worker : workers) {
        worker.join();
    }

    const std::uint64_t checksum =
        std::accumulate(
            checksums.begin(),
            checksums.end(),
            std::uint64_t{0}
        );

    result_sink = checksum;

    // Correctness validation outside timed region.
    if (operation == "copy") {
        if (source != destination) {
            throw std::runtime_error(
                "Copy validation failed."
            );
        }
    }

    if (operation == "write") {
        for (
            std::size_t i = 0;
            i < elements;
            ++i
        ) {
            if (source[i] != i + iterations) {
                throw std::runtime_error(
                    "Write validation failed."
                );
            }
        }
    }

    if (operation == "read") {
        const auto expected =
            std::accumulate(
                source.begin(),
                source.end(),
                std::uint64_t{0}
            ) * iterations;

        if (checksum != expected) {
            throw std::runtime_error(
                "Read validation failed."
            );
        }
    }

    // Copy bandwidth counts payload bytes once.
    // It is not total memory-controller traffic.
    const std::uint64_t processed =
        static_cast<std::uint64_t>(bytes)
        * iterations;

    return {
        operation,
        bytes,
        thread_count,
        iterations,
        processed,
        0,
        elapsed,
        processed / (
            elapsed * 1024.0 * 1024.0 * 1024.0
        ),
        0.0,
        checksum
    };
}

Measurement benchmark_random_latency(
    std::size_t bytes,
    std::uint64_t seed
) {
    validate_parameters(bytes, 1);

    const std::size_t elements =
        bytes / sizeof(std::uint64_t);

    std::vector<std::uint64_t> next(elements);

    {
        std::vector<std::uint64_t> order(elements);

        std::iota(
            order.begin(),
            order.end(),
            std::uint64_t{0}
        );

        std::mt19937_64 generator(seed);

        std::shuffle(
            order.begin(),
            order.end(),
            generator
        );

        // Build one cycle spanning all elements.
        for (
            std::size_t i = 0;
            i < elements;
            ++i
        ) {
            next[order[i]] =
                order[(i + 1) % elements];
        }
    }

    std::uint64_t index = 0;

    // Warm the complete pointer chain.
    for (
        std::size_t i = 0;
        i < elements;
        ++i
    ) {
        index = next[index];
    }

    if (index != 0) {
        throw std::runtime_error(
            "Pointer cycle validation failed."
        );
    }

    const std::uint64_t accesses =
        std::max<std::uint64_t>(
            1000000,
            elements
        );

    memory_barrier(next.data());

    const auto start = Clock::now();

    // Each access depends on the previous access.
    for (
        std::uint64_t i = 0;
        i < accesses;
        ++i
    ) {
        index = next[index];
    }

    memory_barrier(next.data());

    const double elapsed = seconds_since(start);

    result_sink = index;

    if (index >= elements) {
        throw std::runtime_error(
            "Pointer index outside working set."
        );
    }

    return {
        "random_latency",
        bytes,
        1,
        1,
        0,
        accesses,
        elapsed,
        0.0,
        elapsed * 1e9 / accesses,
        index
    };
}

void print_measurement(
    const Measurement& result
) {
    if (
        !std::isfinite(result.elapsed_seconds)
        || result.elapsed_seconds <= 0
    ) {
        throw std::runtime_error(
            "Invalid measurement duration."
        );
    }

    std::cout
        << std::setprecision(12)
        << result.operation << ","
        << result.working_set_bytes << ","
        << result.threads << ","
        << result.iterations << ","
        << result.bytes_processed << ","
        << result.accesses << ","
        << result.elapsed_seconds << ","
        << result.bandwidth_gib_per_second << ","
        << result.latency_ns << ","
        << result.checksum
        << "\n";
}

void self_test() {
    for (const auto& operation :
        {"read", "write", "copy"}
    ) {
        for (unsigned int threads :
            {1U, 2U, 4U}
        ) {
            auto result = benchmark_bandwidth(
                operation,
                16 * KiB,
                threads
            );

            if (
                result.elapsed_seconds <= 0
                || result.bandwidth_gib_per_second <= 0
            ) {
                throw std::runtime_error(
                    "Bandwidth self-test failed."
                );
            }
        }
    }

    auto random = benchmark_random_latency(
        16 * KiB,
        42
    );

    if (
        random.latency_ns <= 0
        || random.accesses == 0
    ) {
        throw std::runtime_error(
            "Random latency self-test failed."
        );
    }

    std::cout << "Native self-tests passed.\n";
}

int main(int argc, char** argv) {
    try {
        if (
            argc == 2
            && std::string(argv[1]) == "--self-test"
        ) {
            self_test();
            return 0;
        }

        if (argc != 5) {
            std::cerr
                << "Usage: memory_benchmark "
                << "<operation> <bytes> "
                << "<threads> <seed>\n";

            return 1;
        }

        const std::string operation = argv[1];

        const auto bytes =
            static_cast<std::size_t>(
                std::stoull(argv[2])
            );

        const auto threads =
            static_cast<unsigned int>(
                std::stoul(argv[3])
            );

        const auto seed =
            std::stoull(argv[4]);

        Measurement result;

        if (operation == "random_latency") {
            if (threads != 1) {
                throw std::invalid_argument(
                    "Random latency uses one thread."
                );
            }

            result = benchmark_random_latency(
                bytes,
                seed
            );
        }

        else {
            result = benchmark_bandwidth(
                operation,
                bytes,
                threads
            );
        }

        print_measurement(result);

        return 0;
    }

    catch (const std::exception& error) {
        std::cerr
            << "Benchmark error: "
            << error.what()
            << "\n";

        return 1;
    }
}
