require "vector-distance"
require "./hnsw/index"

# Pure-Crystal multi-layer Hierarchical Navigable Small World (HNSW)
# approximate nearest-neighbor (ANN) vector index, backed by `VectorDistance`.
#
# `Hnsw` provides `Hnsw::Index` (also aliased as `Hnsw::HnswIndex`), a
# thread-safe, deterministic in-memory vector index supporting:
#
# - All `VectorDistance::Metric` distance metrics (`Cosine`, `L2`,
#   `DotProduct` / `InnerProduct`, `L1` / `Manhattan`, `Hamming`, and `Chebyshev`)
# - Algorithm 4 neighbor diversification with `keepPrunedConnections`
# - Concurrent multi-fiber parallel reads with pooled per-call scratch buffers
# - Predicate-filtered search that traverses the full graph without breaking connectivity
# - Soft-tombstone deletions, ID replacement, automatic entry-point repair, and in-place compaction (`Hnsw::Index#compact!`)
# - Deterministic, CRC32-verified binary persistence (`#save`, `.load`, `#to_bytes`, `.from_bytes`)
#
# ```
# require "hnsw"
#
# index = Hnsw::Index.new(
#   metric: Hnsw::Metric::Cosine,
#   m: 16,
#   ef_construction: 100,
#   ef_search: 50,
#   seed: 42_u64,
# )
#
# index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
# index.add(2_i64, [0.9_f32, 0.1_f32, 0.0_f32])
# index.add(3_i64, [0.0_f32, 1.0_f32, 0.0_f32])
#
# # Find the 2 nearest neighbors as Array({Int64, Float64})
# hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 2)
# hits.map(&.[0]) # => [1, 2]
#
# # Filter results by ID predicate while still traversing the full graph
# even_hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 2) { |id| id.even? }
# even_hits.map(&.[0]) # => [2]
#
# # Soft-delete, compact, and round-trip through CRC32-verified binary bytes
# index.delete(2_i64) # => true
# index.compact!
# restored = Hnsw::Index.from_bytes(index.to_bytes)
# restored.size # => 2
# ```
module Hnsw
  # Current semantic version of the `hnsw` shard.
  VERSION = "1.0.0"

  # Exception raised when loading corrupted, truncated, or invalid serialized
  # index payloads. Aliases `VectorDistance::Error`.
  alias Error = VectorDistance::Error

  # Distance metric used to measure vector similarity in `Hnsw::Index`.
  # Aliases `VectorDistance::Metric`.
  alias Metric = VectorDistance::Metric

  # Compatibility alias for `Hnsw::Index`.
  alias HnswIndex = Index
end
