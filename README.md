# hnsw

Pure-Crystal multi-layer Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor vector index, backed by [`vector-distance`](https://github.com/algo-cr/vector-distance).

## Features

- **Multi-layer HNSW Graph (`Hnsw::Index` / `Hnsw::HnswIndex`)**
  - Algorithm 4 neighbor diversification heuristic (`keepPrunedConnections = true`)
  - Contiguous flat arena storage for vectors, level-0 adjacency lists, and cached edge distances
  - Supports all `VectorDistance::Metric` metrics: `Cosine`, `L2`, `DotProduct` (`InnerProduct`), `L1` (`Manhattan`), `Hamming`, and `Chebyshev`
  - Deterministic RNG seeding (`Random::PCG32`)
- **Concurrency & Performance**
  - Thread-safe with `Sync::RWLock` (concurrent reads) and pooled per-call `SearchScratch` guarded by `Sync::Mutex`
  - Compatible with `-Dexecution_context` (`Fiber::ExecutionContext::Parallel`)
- **Mutations & Filtering**
  - Predicate-filtered search traversing the full graph without breaking connectivity
  - Soft-tombstone deletion (`#delete`), ID replacement, automatic entry-point repair, and in-place graph compaction (`#compact!`)
- **CRC32-Verified Binary Persistence**
  - Deterministic binary format (`"VHNS"` magic header + trailing IEEE CRC32 checksum)
  - `#save(io | path)`, `.load(io | path)`, `#to_bytes`, and `.from_bytes`

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  hnsw:
    github: algo-cr/hnsw
    branch: main
```

## Usage

```crystal
require "hnsw"

index = Hnsw::Index.new(
  metric: Hnsw::Metric::Cosine,
  m: 16,
  ef_construction: 100,
  ef_search: 50,
  seed: 42_u64,
)

index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
index.add(2_i64, [0.9_f32, 0.1_f32, 0.0_f32])
index.add(3_i64, [0.0_f32, 1.0_f32, 0.0_f32])

# Top-k nearest neighbors: Array({Int64, Float64})
hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 2)

# Predicate-filtered search
even_hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 2) { |id| id.even? }

# Soft-delete & compact
index.delete(2_i64)
index.compact!

# Binary persistence with CRC32 verification
bytes = index.to_bytes
restored = Hnsw::Index.from_bytes(bytes)
```

## Development & Benchmarks

```sh
crystal tool format --check src spec bench
crystal spec --verbose
crystal spec -Dexecution_context --verbose
crystal build --release --no-debug -Dexecution_context bench/benchmark.cr -o /tmp/hnsw_bench
/tmp/hnsw_bench
/tmp/hnsw_bench --json
```

## License

MIT — see [LICENSE](LICENSE).
