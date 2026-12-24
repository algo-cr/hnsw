# hnsw

Pure-Crystal multi-layer Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor vector index, backed by [`vector-distance`](https://github.com/algo-cr/vector-distance).

## Features

- **Multi-layer HNSW Graph (`Hnsw::Index` / `Hnsw::HnswIndex`)**
  - Algorithm 4 neighbor diversification heuristic (`keepPrunedConnections = true`)
  - Contiguous flat arena storage for vectors, level-0 adjacency lists, and cached edge distances
  - Supports all `VectorDistance::Metric` metrics: `Cosine`, `L2`, `DotProduct` (`InnerProduct`), `L1` (`Manhattan`), `Hamming`, and `Chebyshev`
  - Deterministic RNG seeding (`Random::PCG32`)
- **Concurrency & Performance**
  - Thread-safe with `Sync::RWLock` (concurrent reads) and pooled per-call scratch state guarded by `Sync::Mutex`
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
    version: ~> 1.0.0
```

Then run `shards install`.

## Usage

### Indexing, Searching, Filtering, and Compaction

```crystal
require "hnsw"

index = Hnsw::Index.new(
  metric: Hnsw::Metric::Cosine,
  m: 16,
  ef_construction: 100,
  ef_search: 50,
  seed: 42_u64,
)

# Insert vectors as Array(Float32) or Slice(Float32)
index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
index.add(2_i64, [0.9_f32, 0.1_f32, 0.0_f32])
index.add(3_i64, Slice[0.0_f32, 1.0_f32, 0.0_f32])

# Top-k nearest neighbors: Array({Int64, Float64}) sorted ascending by distance
hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 2)
puts hits # => [{1, 0.0}, {2, 0.0061...}]

# Override candidate beam width for a single query
more_accurate = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 2, ef: 128)

# Predicate-filtered search (traverses the full graph, returns only matching IDs)
even_hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 2) { |id| id.even? }
puts even_hits # => [{2, 0.0061...}]

# Soft-delete and reclaim tombstones with in-place compaction
index.delete(2_i64) # => true
index.size          # => 2
index.total_nodes   # => 3
index.compact!
index.total_nodes   # => 2
```

### Binary Persistence

`Hnsw::Index` serializes deterministically with a `"VHNS"` magic header and a trailing IEEE CRC32 checksum. Corrupted or truncated payloads raise `Hnsw::Error` (`VectorDistance::Error`).

```crystal
require "hnsw"

index = Hnsw::Index.new(metric: Hnsw::Metric::L2, seed: 42_u64)
index.add(1_i64, [0.0_f32, 0.0_f32])
index.add(2_i64, [3.0_f32, 4.0_f32])

# Round-trip via Bytes
bytes = index.to_bytes
restored = Hnsw::Index.from_bytes(bytes)
puts restored.search([0.0_f32, 0.0_f32], k: 2) # => [{1, 0.0}, {2, 5.0}]

# Round-trip via IO or file path
io = IO::Memory.new
index.save(io)
io.rewind
from_io = Hnsw::Index.load(io)
```

## Distance Metrics & Parameters

| Metric | Distance Returned (smaller is closer) |
| --- | --- |
| `Hnsw::Metric::Cosine` | `1.0 - cosine_similarity` (clamped to `0.0..2.0`; vectors unit-normalized internally) |
| `Hnsw::Metric::L2` | Euclidean distance (`sqrt(sum((a[i] - b[i])^2))`) |
| `Hnsw::Metric::DotProduct` (`InnerProduct`) | Negated dot product (`-dot(a, b)`) |
| `Hnsw::Metric::L1` (`Manhattan`) | Sum of absolute differences |
| `Hnsw::Metric::Hamming` | Count of differing coordinates |
| `Hnsw::Metric::Chebyshev` | Maximum absolute coordinate difference |

| Parameter | Default | Description |
| --- | --- | --- |
| `m` | `16` | Max links per node on upper layers (`>= 2`; level-0 cap is `2 * m`) |
| `ef_construction` | `100` | Candidate beam width during `#add` (`>= 1`) |
| `ef_search` | `50` | Default candidate beam width during `#search` (`>= 1`; mutable via `#ef_search=`) |
| `seed` | `42_u64` | `Random::PCG32` seed for deterministic level assignment |

## Development & Benchmarks

```sh
crystal tool format --check src spec bench
crystal docs
crystal spec --verbose
crystal spec -Dexecution_context --verbose
crystal build --release --no-debug -Dexecution_context bench/benchmark.cr -o /tmp/hnsw_bench
/tmp/hnsw_bench
/tmp/hnsw_bench --json
```

## License

MIT — see [LICENSE](LICENSE).
