require "digest/crc32"
require "sync"
require "vector-distance"

module Hnsw
  # Pure-Crystal multi-layer Hierarchical Navigable Small World (HNSW)
  # approximate nearest-neighbor index (Malkov & Yashunin, 2018).
  #
  # Supports `Cosine`, `L2`, `DotProduct` (`InnerProduct`), `L1` (`Manhattan`),
  # `Hamming`, and `Chebyshev` metrics via `VectorDistance`, Algorithm 4 neighbor
  # diversification with `keepPrunedConnections`, deterministic RNG seeding,
  # concurrent multi-fiber parallel reads with pooled per-call scratch state,
  # predicate filtering, soft-tombstone deletions with entry-point repair and
  # `#compact!`, and CRC32-verified binary persistence (`#save` / `.load` /
  # `#to_bytes` / `.from_bytes`).
  #
  # ### Distance Semantics
  #
  # All search results are returned as `{id, distance}` tuples sorted in
  # ascending distance order (smaller is closer):
  #
  # - `Metric::Cosine`: `1.0 - cosine_similarity`, clamped to `0.0..2.0`
  #   (vectors are unit-normalized on insertion and query; zero-norm vectors
  #   have distance `1.0`).
  # - `Metric::L2`: Euclidean distance (`sqrt(sum((a[i] - b[i])^2))`).
  # - `Metric::DotProduct` (`Metric::InnerProduct`): negated dot product
  #   (`-dot(a, b)`), so larger dot products sort first.
  # - `Metric::L1` (`Metric::Manhattan`): sum of absolute element differences.
  # - `Metric::Hamming`: count of coordinates where `a[i] != b[i]`.
  # - `Metric::Chebyshev`: maximum absolute element difference.
  #
  # ### Thread Safety
  #
  # Read operations (`#search`, `#size`, `#total_nodes`, `#empty?`, `#contains?`,
  # `#to_bytes`, `#save`) acquire a shared `Sync::RWLock` read lock and can run
  # concurrently across fibers and threads (including `-Dexecution_context`).
  # Mutating operations (`#add`, `#delete`, `#compact!`) acquire an exclusive
  # write lock.
  #
  # ```
  # require "hnsw"
  #
  # index = Hnsw::Index.new(
  #   metric: Hnsw::Metric::L2,
  #   m: 16,
  #   ef_construction: 100,
  #   ef_search: 50,
  #   seed: 42_u64,
  # )
  #
  # index.add(10_i64, [0.0_f32, 0.0_f32])
  # index.add(20_i64, [3.0_f32, 4.0_f32])
  # index.add(30_i64, [0.5_f32, 0.5_f32])
  #
  # hits = index.search([0.0_f32, 0.0_f32], k: 2)
  # hits.map(&.[0]) # => [10, 30]
  # ```
  class Index
    # Four-byte ASCII magic header (`"VHNS"`) written at the beginning of every
    # serialized `Hnsw::Index` binary payload.
    MAGIC = Bytes[86, 72, 78, 83] # "VHNS"

    # Binary serialization format version checked by `.from_bytes` and `.load`.
    VERSION = 1_u16

    private struct Candidate
      include Comparable(Candidate)

      getter dist : Float32
      getter node : Int32

      def initialize(@dist : Float32, @node : Int32)
      end

      def <=>(other : Candidate) : Int32
        cmp = (@dist <=> other.dist) || (@dist.nan? ? (other.dist.nan? ? 0 : 1) : -1)
        return cmp if cmp != 0
        @node <=> other.node
      end
    end

    # Zero-allocation reusable binary min-heap keyed by `Candidate#dist` (smallest on top).
    private class MinHeap
      @buf : Pointer(Candidate)
      @size : Int32
      @cap : Int32

      def initialize(initial_capacity : Int32 = 64)
        @cap = Math.max(16, initial_capacity)
        @buf = Pointer(Candidate).malloc(@cap)
        @size = 0
      end

      @[AlwaysInline]
      def clear : Nil
        @size = 0
      end

      @[AlwaysInline]
      def size : Int32
        @size
      end

      @[AlwaysInline]
      def empty? : Bool
        @size == 0
      end

      @[AlwaysInline]
      def peek : Candidate
        @buf[0]
      end

      @[AlwaysInline]
      def push(item : Candidate) : Nil
        idx = @size
        grow if idx >= @cap
        @size = idx + 1
        ptr = @buf
        d = item.dist
        while idx > 0
          parent = (idx - 1) >> 1
          p_item = ptr[parent]
          if d < p_item.dist
            ptr[idx] = p_item
            idx = parent
          else
            break
          end
        end
        ptr[idx] = item
      end

      @[AlwaysInline]
      def pop : Candidate
        ptr = @buf
        top = ptr[0]
        n = @size - 1
        @size = n
        if n > 0
          last = ptr[n]
          d = last.dist
          idx = 0
          half = n >> 1
          while idx < half
            left = (idx << 1) + 1
            right = left + 1
            smallest = left
            smallest_item = ptr[left]
            if right < n
              r_item = ptr[right]
              if r_item.dist < smallest_item.dist
                smallest = right
                smallest_item = r_item
              end
            end
            if smallest_item.dist < d
              ptr[idx] = smallest_item
              idx = smallest
            else
              break
            end
          end
          ptr[idx] = last
        end
        top
      end

      @[NoInline]
      private def grow : Nil
        new_cap = @cap << 1
        @buf = @buf.realloc(new_cap)
        @cap = new_cap
      end
    end

    # Zero-allocation reusable binary max-heap keyed by `Candidate#dist` (largest on top).
    private class MaxHeap
      @buf : Pointer(Candidate)
      @size : Int32
      @cap : Int32

      def initialize(initial_capacity : Int32 = 64)
        @cap = Math.max(16, initial_capacity)
        @buf = Pointer(Candidate).malloc(@cap)
        @size = 0
      end

      @[AlwaysInline]
      def clear : Nil
        @size = 0
      end

      @[AlwaysInline]
      def size : Int32
        @size
      end

      @[AlwaysInline]
      def empty? : Bool
        @size == 0
      end

      @[AlwaysInline]
      def peek : Candidate
        @buf[0]
      end

      @[AlwaysInline]
      def ensure_capacity(needed : Int32) : Nil
        grow_to(needed) if needed > @cap
      end

      @[AlwaysInline]
      def push(item : Candidate) : Nil
        idx = @size
        grow_to(idx + 1) if idx >= @cap
        @size = idx + 1
        ptr = @buf
        d = item.dist
        while idx > 0
          parent = (idx - 1) >> 1
          p_item = ptr[parent]
          if d > p_item.dist
            ptr[idx] = p_item
            idx = parent
          else
            break
          end
        end
        ptr[idx] = item
      end

      @[AlwaysInline]
      def replace_top(item : Candidate) : Nil
        sift_down_item(@buf, item, 0, @size)
      end

      # In-place heapsort of the max-heap into ascending `dist` order (zero allocations).
      def sort_ascending_in_place : Slice(Candidate)
        n = @size
        ptr = @buf
        i = n - 1
        while i > 0
          top = ptr[0]
          last = ptr[i]
          ptr[i] = top
          sift_down_item(ptr, last, 0, i)
          i -= 1
        end
        Slice.new(ptr, n)
      end

      @[AlwaysInline]
      private def sift_down_item(ptr : Pointer(Candidate), item : Candidate, idx : Int32, n : Int32) : Nil
        d = item.dist
        half = n >> 1
        while idx < half
          left = (idx << 1) + 1
          right = left + 1
          largest = left
          largest_item = ptr[left]
          if right < n
            r_item = ptr[right]
            if r_item.dist > largest_item.dist
              largest = right
              largest_item = r_item
            end
          end
          if largest_item.dist > d
            ptr[idx] = largest_item
            idx = largest
          else
            break
          end
        end
        ptr[idx] = item
      end

      @[NoInline]
      private def grow_to(needed : Int32) : Nil
        new_cap = @cap << 1
        new_cap = needed if new_cap < needed
        @buf = @buf.realloc(new_cap)
        @cap = new_cap
      end
    end

    # Per-search-call scratch state pooled across concurrent reader fibers
    # so no mutable heaps/visited arrays are ever shared across threads/fibers.
    private class SearchScratch
      getter visited : Pointer(UInt16)
      getter visited_cap : Int32
      getter cand_heap : MinHeap
      getter res_heap : MaxHeap
      getter query_buf : Pointer(Float32)
      getter query_dim : Int32
      getter unvis_buf : Pointer(Int32)
      getter unvis_cap : Int32
      @visited_epoch : UInt16 = 0_u16

      def initialize(init_heap_cap : Int32 = 64)
        @visited = Pointer(UInt16).null
        @visited_cap = 0
        @cand_heap = MinHeap.new(init_heap_cap * 2)
        @res_heap = MaxHeap.new(init_heap_cap)
        @query_buf = Pointer(Float32).null
        @query_dim = 0
        @unvis_cap = 64
        @unvis_buf = Pointer(Int32).malloc(@unvis_cap)
      end

      @[AlwaysInline]
      def ensure_capacity(node_count : Int32, dim : Int32, max_deg : Int32 = 64) : Nil
        if node_count > @visited_cap
          new_cap = @visited_cap == 0 ? Math.max(256, node_count) : Math.max(@visited_cap * 2, node_count)
          if @visited.null?
            @visited = Pointer(UInt16).malloc(new_cap, 0_u16)
          else
            @visited = @visited.realloc(new_cap)
            (@visited + @visited_cap).clear(new_cap - @visited_cap)
          end
          @visited_cap = new_cap
        end
        if dim > @query_dim
          @query_buf = @query_buf.null? ? Pointer(Float32).malloc(dim) : @query_buf.realloc(dim)
          @query_dim = dim
        end
        if max_deg > @unvis_cap
          @unvis_buf = @unvis_buf.realloc(max_deg)
          @unvis_cap = max_deg
        end
      end

      @[AlwaysInline]
      def next_epoch(node_count : Int32) : UInt16
        @visited_epoch &+= 1_u16
        if @visited_epoch == 0_u16
          @visited.clear(node_count) if node_count > 0
          @visited_epoch = 1_u16
        end
        @visited_epoch
      end
    end

    # Distance metric used for graph construction and search.
    getter metric : VectorDistance::Metric

    # Maximum number of bidirectional links per node on upper layers (`level >= 1`).
    getter m : Int32

    # Maximum number of links per node on the base layer (`level == 0`), equal to `2 * m`.
    getter m_max0 : Int32

    # Dynamic candidate beam width used while inserting vectors into the graph.
    getter ef_construction : Int32

    # Default dynamic candidate beam width used by `#search` when no per-call
    # `ef` override is supplied. Increasing `ef_search` improves recall at the
    # cost of higher query latency.
    property ef_search : Int32

    # Fixed dimensionality of vectors stored in this index, or `nil` before the
    # first vector has been inserted.
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @pool_mutex = Sync::Mutex.new
    @scratch_slots : Array(SearchScratch)
    @scratch_free_mask : Atomic(UInt64)
    @write_scratch : SearchScratch

    @dim : Int32 = 0
    @m_l : Float64
    @rng : Random::PCG32
    @id_to_node : Hash(Int64, Int32)
    @node_ids : Array(Int64)
    @deleted : Array(Bool)
    @live_count : Int32 = 0

    # Contiguous arena storage for vectors and level-0 adjacency lists + cached edge distances.
    @node_cap : Int32 = 0
    @vec_buf : Pointer(Float32) = Pointer(Float32).null
    @l0_stride : Int32
    @l0_neighbors : Pointer(Int32) = Pointer(Int32).null
    @l0_dists : Pointer(Float32) = Pointer(Float32).null
    @l0_counts : Pointer(Int32) = Pointer(Int32).null
    @upper_neighbors : Array(Array(Array(Int32))?)

    # Writer-only scratch buffers (guarded by `@lock.write`).
    @selected_buf : Pointer(Candidate)
    @selected_cap : Int32
    @selected_len : Int32 = 0
    @sel_vecs : Pointer(Pointer(Float32))
    @pruned_buf : Pointer(Candidate)
    @pruned_cap : Int32
    @shrink_buf : Pointer(Candidate)
    @shrink_cap : Int32

    @entry_point : Int32 = -1
    @max_level : Int32 = -1

    # Creates a new empty `Hnsw::Index`.
    #
    # - `metric`: Distance metric used to compare vectors (defaults to `Metric::Cosine`).
    # - `m`: Maximum outgoing links per node on upper layers (`>= 2`, default `16`).
    #   Base layer links are capped at `m_max0 = 2 * m`. Higher values increase
    #   recall and memory usage.
    # - `ef_construction`: Candidate beam width during `#add` (`>= 1`, default `100`).
    #   Higher values build a more accurate graph at slower insertion throughput.
    # - `ef_search`: Default candidate beam width during `#search` (`>= 1`, default `50`).
    # - `seed`: Seed for the internal `Random::PCG32` generator controlling
    #   probabilistic layer assignment, making index builds deterministic.
    #
    # Raises `ArgumentError` if `m < 2`, `ef_construction < 1`, or `ef_search < 1`.
    #
    # ```
    # index = Hnsw::Index.new(
    #   metric: Hnsw::Metric::Cosine,
    #   m: 16,
    #   ef_construction: 120,
    #   ef_search: 64,
    #   seed: 42_u64,
    # )
    # ```
    def initialize(
      @metric : VectorDistance::Metric = VectorDistance::Metric::Cosine,
      @m : Int32 = 16,
      @ef_construction : Int32 = 100,
      @ef_search : Int32 = 50,
      seed : UInt64 = 42_u64,
    )
      raise ArgumentError.new("HNSW m must be >= 2, got #{@m}") if @m < 2
      raise ArgumentError.new("HNSW ef_construction must be >= 1, got #{@ef_construction}") if @ef_construction < 1
      raise ArgumentError.new("HNSW ef_search must be >= 1, got #{@ef_search}") if @ef_search < 1

      @m_max0 = @m * 2
      @l0_stride = @m_max0
      @m_l = 1.0 / Math.log(@m.to_f64)
      @rng = Random::PCG32.new(seed)
      @id_to_node = {} of Int64 => Int32
      @node_ids = [] of Int64
      @deleted = [] of Bool
      @upper_neighbors = [] of Array(Array(Int32))?
      @dimension = nil

      init_cap = Math.max(@ef_construction, @ef_search) + 16
      @write_scratch = SearchScratch.new(init_cap)
      @scratch_slots = [SearchScratch.new(init_cap)]
      @scratch_free_mask = Atomic(UInt64).new(1_u64)
      @selected_cap = @m_max0 + 4
      @selected_buf = Pointer(Candidate).malloc(@selected_cap)
      @sel_vecs = Pointer(Pointer(Float32)).malloc(@selected_cap)
      @pruned_cap = Math.max(@ef_construction, @m_max0) + 4
      @pruned_buf = Pointer(Candidate).malloc(@pruned_cap)
      @shrink_cap = @m_max0 + 4
      @shrink_buf = Pointer(Candidate).malloc(@shrink_cap)
    end

    # Returns the number of active (non-deleted) vectors currently indexed.
    def size : Int32
      @lock.read { @live_count }
    end

    # Returns the total number of internal graph nodes, including both active
    # vectors and soft-deleted tombstones. Calling `#compact!` reclaims
    # tombstoned nodes so `total_nodes == size`.
    def total_nodes : Int32
      @lock.read { @node_ids.size }
    end

    # Returns `true` if the index contains no active vectors (`#size == 0`).
    def empty? : Bool
      size == 0
    end

    # Returns `true` if an active (non-deleted) vector is currently stored under `id`.
    def contains?(id : Int64) : Bool
      @lock.read { @id_to_node.has_key?(id) }
    end

    # Inserts `vector` under `id`, or replaces the existing vector if `id` is
    # already present (soft-tombstoning the previous node).
    #
    # The first inserted vector locks `#dimension` for all subsequent `#add` and
    # `#search` calls. Accepts either an `Array(Float32)` or a `Slice(Float32)`.
    #
    # Raises `ArgumentError` if `vector` is empty, contains non-finite values
    # (`NaN`, `±Infinity`), or does not match `#dimension`.
    #
    # ```
    # index = Hnsw::Index.new(metric: Hnsw::Metric::Cosine)
    # index.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32])
    # index.add(2_i64, Slice[0.0_f32, 1.0_f32, 0.0_f32])
    # index.size # => 2
    # ```
    def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
      src_ptr = vector.to_unsafe
      src_len = vector.size
      raise ArgumentError.new("Cannot insert an empty vector into Hnsw::Index") if src_len == 0
      VectorDistance.validate_finite!(src_ptr, src_len)

      @lock.write do
        add_unlocked(id, src_ptr, src_len)
      end
    end

    # Soft-deletes the vector stored under `id` by marking its internal node as
    # a tombstone, repairing the graph entry point if the entry node was deleted.
    #
    # Returns `true` if `id` existed and was removed, or `false` if `id` was not
    # present. Tombstoned nodes are omitted from `#search` results and reclaimed
    # when `#compact!` is called.
    def delete(id : Int64) : Bool
      @lock.write do
        node = @id_to_node.delete(id)
        return false unless node
        unless @deleted[node]
          @deleted[node] = true
          @live_count -= 1
        end
        if node == @entry_point
          repair_entry_point_unlocked
        end
        true
      end
    end

    # Rebuilds the HNSW graph cleanly in-place from all active (non-deleted)
    # vectors, reclaiming all tombstone nodes and restoring optimal connectivity.
    #
    # This is a no-op if no nodes have been soft-deleted (`#size == #total_nodes`).
    #
    # ```
    # index = Hnsw::Index.new(metric: Hnsw::Metric::L2)
    # index.add(1_i64, [1.0_f32, 0.0_f32])
    # index.add(2_i64, [0.0_f32, 1.0_f32])
    # index.delete(1_i64)
    # index.total_nodes # => 2
    # index.compact!
    # index.total_nodes # => 1
    # ```
    def compact! : Nil
      @lock.write do
        return if @live_count == @node_ids.size
        dim = @dim
        if @live_count == 0
          reset_graph_unlocked
          return
        end

        live_ids = Array(Int64).new(@live_count)
        live_vecs = Pointer(Float32).malloc(@live_count.to_i64 * dim)
        k = 0
        @node_ids.size.times do |node|
          next if @deleted[node]
          live_ids << @node_ids[node]
          (live_vecs + k.to_i64 * dim).copy_from(@vec_buf + node.to_i64 * dim, dim)
          k += 1
        end

        reset_graph_unlocked
        @dim = dim
        @dimension = dim
        k.times do |i|
          add_unlocked(live_ids[i], live_vecs + i.to_i64 * dim, dim)
        end
      end
    end

    # Searches for up to `k` nearest active neighbors to `query`, returning
    # `{id, distance}` tuples sorted in ascending distance order.
    #
    # - `query`: Query vector as an `Array(Float32)` or `Slice(Float32)`.
    # - `k`: Maximum number of nearest neighbors to return (returns `[]` when `k <= 0`
    #   or the index is empty).
    # - `ef`: Optional per-query candidate beam width overriding `#ef_search`
    #   (clamped to at least `min(k, size)`).
    #
    # Thread-safe for concurrent parallel reads. Raises `ArgumentError` if
    # `query` contains non-finite values (`NaN`, `±Infinity`) or if its length
    # does not match `#dimension` on a non-empty index.
    #
    # ```
    # hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 5, ef: 64)
    # hits.each do |id, distance|
    #   puts "#{id}: #{distance}"
    # end
    # ```
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      ef : Int32? = nil,
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      @lock.read do
        return [] of {Int64, Float64} if @live_count == 0 || @entry_point < 0
        dim = @dim
        unless query.size == dim
          raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
        end

        scratch, slot_idx = acquire_scratch
        begin
          scratch.ensure_capacity(@node_ids.size, dim, @l0_stride)
          qptr = if @metric.cosine?
                   copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                   scratch.query_buf
                 else
                   query.to_unsafe
                 end

          target_k = Math.min(k, @live_count)
          deleted_count = @node_ids.size - @live_count
          ef_val = Math.max(ef || @ef_search, target_k)
          if deleted_count > 0
            ef_val = Math.min(@node_ids.size, ef_val + deleted_count)
          end

          curr = @entry_point
          curr_dist = distance_ptr_to_node(qptr, curr)

          lc = @max_level
          while lc > 0
            curr, curr_dist = greedy_search_layer_upper(qptr, curr, curr_dist, lc)
            lc -= 1
          end

          candidates = search_layer_l0(qptr, curr, curr_dist, ef_val, scratch)

          results = Array({Int64, Float64}).new(target_k)
          cptr = candidates.to_unsafe
          c_len = candidates.size
          del_ptr = @deleted.to_unsafe
          ids_ptr = @node_ids.to_unsafe

          i = 0
          while i < c_len
            cand = cptr[i]
            i += 1
            next if del_ptr[cand.node]
            results << {ids_ptr[cand.node], finalize_distance(cand.dist)}
            break if results.size >= target_k
          end
          results
        ensure
          release_scratch(slot_idx)
        end
      end
    end

    # Predicate-filtered nearest-neighbor search returning up to `k` `{id, distance}`
    # tuples sorted in ascending distance order.
    #
    # Traverses the full HNSW graph (using both matching and non-matching nodes
    # as intermediate hops) so connectivity is never broken by selective filters,
    # while keeping only active nodes for which `filter` returns `true` in the
    # top-`ef` result beam.
    #
    # Thread-safe for concurrent parallel reads. Raises `ArgumentError` if
    # `query` contains non-finite values (`NaN`, `±Infinity`) or if its length
    # does not match `#dimension` on a non-empty index.
    #
    # ```
    # even_hits = index.search([1.0_f32, 0.0_f32, 0.0_f32], k: 5) { |id| id.even? }
    # ```
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      ef : Int32? = nil,
      &filter : Int64 -> Bool
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      @lock.read do
        return [] of {Int64, Float64} if @live_count == 0 || @entry_point < 0
        dim = @dim
        unless query.size == dim
          raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
        end

        scratch, slot_idx = acquire_scratch
        begin
          scratch.ensure_capacity(@node_ids.size, dim, @l0_stride)
          qptr = if @metric.cosine?
                   copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                   scratch.query_buf
                 else
                   query.to_unsafe
                 end

          target_k = Math.min(k, @live_count)
          ef_val = Math.max(ef || @ef_search, target_k)

          curr = @entry_point
          curr_dist = distance_ptr_to_node(qptr, curr)

          lc = @max_level
          while lc > 0
            curr, curr_dist = greedy_search_layer_upper(qptr, curr, curr_dist, lc)
            lc -= 1
          end

          candidates = search_layer_l0_filtered(qptr, curr, curr_dist, ef_val, scratch, &filter)

          count = Math.min(target_k, candidates.size)
          results = Array({Int64, Float64}).new(count)
          cptr = candidates.to_unsafe
          ids_ptr = @node_ids.to_unsafe
          i = 0
          while i < count
            cand = cptr[i]
            results << {ids_ptr[cand.node], finalize_distance(cand.dist)}
            i += 1
          end
          results
        ensure
          release_scratch(slot_idx)
        end
      end
    end

    # Serializes this index deterministically to a `Bytes` buffer with a `"VHNS"`
    # magic header (`MAGIC`), format version (`VERSION`), full graph state, and
    # trailing little-endian IEEE CRC32 checksum.
    #
    # Thread-safe (acquires a shared read lock).
    #
    # ```
    # bytes = index.to_bytes
    # restored = Hnsw::Index.from_bytes(bytes)
    # ```
    def to_bytes : Bytes
      @lock.read { to_bytes_unlocked }
    end

    # Serializes this index deterministically to `io` with a `"VHNS"` magic
    # header and trailing little-endian IEEE CRC32 checksum.
    def save(io : IO) : Nil
      bytes = @lock.read { to_bytes_unlocked }
      io.write(bytes)
    end

    # Serializes this index to the file at `path` (creating or overwriting it).
    def save(path : String) : Nil
      File.open(path, "wb") { |f| save(f) }
    end

    # Loads an `Hnsw::Index` from binary `io`, validating the magic header,
    # format version, structural bounds, vector finiteness, and trailing IEEE
    # CRC32 checksum.
    #
    # Raises `Hnsw::Error` (`VectorDistance::Error`) if the payload is truncated,
    # corrupted, or uses an unsupported version or unknown metric.
    def self.load(io : IO) : Index
      raw = io.getb_to_end
      from_bytes(raw)
    end

    # Loads an `Hnsw::Index` from the file at `path`.
    #
    # Raises `Hnsw::Error` (`VectorDistance::Error`) if the file contents fail
    # header, bounds, finiteness, or CRC32 validation.
    def self.load(path : String) : Index
      File.open(path, "rb") { |f| load(f) }
    end

    # Deserializes an `Hnsw::Index` from a `Bytes` buffer previously created by
    # `#to_bytes` or `#save`.
    #
    # Validates the `"VHNS"` magic header (`MAGIC`), format version (`VERSION`),
    # header parameters, vector finiteness, adjacency bounds, and trailing IEEE
    # CRC32 checksum.
    #
    # Raises `Hnsw::Error` (`VectorDistance::Error`) if validation fails.
    #
    # ```
    # bytes = index.to_bytes
    # restored = Hnsw::Index.from_bytes(bytes)
    # restored.size == index.size # => true
    # ```
    def self.from_bytes(bytes : Bytes) : Index
      raise VectorDistance::Error.new("Hnsw::Index binary payload too short (#{bytes.size} bytes)") if bytes.size < 48
      body_len = bytes.size - 4
      stored_crc = IO::ByteFormat::LittleEndian.decode(UInt32, bytes[body_len, 4])
      actual_crc = Digest::CRC32.checksum(bytes[0, body_len])
      raise VectorDistance::Error.new("Hnsw::Index binary CRC32 checksum mismatch") unless stored_crc == actual_crc

      unless bytes[0] == MAGIC[0] && bytes[1] == MAGIC[1] && bytes[2] == MAGIC[2] && bytes[3] == MAGIC[3]
        raise VectorDistance::Error.new("Invalid Hnsw::Index magic header")
      end

      pos = 4
      le = IO::ByteFormat::LittleEndian
      version = le.decode(UInt16, bytes[pos, 2]); pos += 2
      raise VectorDistance::Error.new("Unsupported Hnsw::Index format version #{version}") unless version == VERSION

      metric_raw = bytes[pos]; pos += 1
      metric = VectorDistance::Metric.from_value?(metric_raw) || raise VectorDistance::Error.new("Unknown Hnsw::Index metric #{metric_raw}")
      _flags = bytes[pos]; pos += 1

      m = le.decode(Int32, bytes[pos, 4]); pos += 4
      m_max0 = le.decode(Int32, bytes[pos, 4]); pos += 4
      ef_c = le.decode(Int32, bytes[pos, 4]); pos += 4
      ef_s = le.decode(Int32, bytes[pos, 4]); pos += 4
      dim = le.decode(Int32, bytes[pos, 4]); pos += 4
      node_count = le.decode(Int32, bytes[pos, 4]); pos += 4
      live_count = le.decode(Int32, bytes[pos, 4]); pos += 4
      entry_point = le.decode(Int32, bytes[pos, 4]); pos += 4
      max_level = le.decode(Int32, bytes[pos, 4]); pos += 4

      raise VectorDistance::Error.new("Corrupted Hnsw::Index header parameters") if m < 2 || m_max0 < 2 || ef_c < 1 || ef_s < 1 || dim < 0 || node_count < 0 || live_count < 0 || live_count > node_count || max_level < -1
      if node_count > 0 && (dim == 0 || entry_point < -1 || entry_point >= node_count)
        raise VectorDistance::Error.new("Corrupted Hnsw::Index entry_point/dim")
      end

      min_node_bytes = node_count.to_u128 * (8_u128 + 1_u128 + dim.to_u128 * 4_u128 + 4_u128 + 1_u128)
      if min_node_bytes > (body_len - pos).to_u128
        raise VectorDistance::Error.new("Corrupted Hnsw::Index payload: node_count #{node_count} exceeds remaining bytes")
      end

      idx = Index.new(metric: metric, m: m, ef_construction: ef_c, ef_search: ef_s)
      idx.restore_from_reader(bytes, pos, body_len, m_max0, dim, node_count, live_count, entry_point, max_level)
      idx
    end

    private def to_bytes_unlocked : Bytes
      le = IO::ByteFormat::LittleEndian
      io = IO::Memory.new(64 + @node_ids.size * (@dim * 4 + 32))
      io.write(MAGIC)
      io.write_bytes(VERSION, le)
      io.write_byte(@metric.value)
      io.write_byte(0_u8) # reserved flags
      io.write_bytes(@m, le)
      io.write_bytes(@m_max0, le)
      io.write_bytes(@ef_construction, le)
      io.write_bytes(@ef_search, le)
      io.write_bytes(@dim, le)
      io.write_bytes(@node_ids.size, le)
      io.write_bytes(@live_count, le)
      io.write_bytes(@entry_point, le)
      io.write_bytes(@max_level, le)

      n = @node_ids.size
      n.times { |i| io.write_bytes(@node_ids[i], le) }
      n.times { |i| io.write_byte(@deleted[i] ? 1_u8 : 0_u8) }

      if n > 0 && @dim > 0
        vec_floats = n.to_i64 * @dim
        {% if flag?(:big_endian) %}
          vec_floats.times { |i| io.write_bytes(@vec_buf[i], le) }
        {% else %}
          io.write(Slice.new(@vec_buf.as(Pointer(UInt8)), (vec_floats * 4).to_i32))
        {% end %}
      end

      # Level-0 adjacency + cached distances
      n.times do |node|
        cnt = @l0_counts[node]
        io.write_bytes(cnt, le)
        base = node.to_i64 * @l0_stride
        cnt.times do |k|
          io.write_bytes(@l0_neighbors[base + k], le)
          io.write_bytes(@l0_dists[base + k], le)
        end
      end

      # Upper levels adjacency
      n.times do |node|
        if upper = @upper_neighbors[node]
          io.write_byte(upper.size.to_u8)
          upper.each do |edges|
            io.write_bytes(edges.size, le)
            edges.each { |nb| io.write_bytes(nb, le) }
          end
        else
          io.write_byte(0_u8)
        end
      end

      body = io.to_slice
      crc = Digest::CRC32.checksum(body)
      io.write_bytes(crc, le)
      io.to_slice
    end

    # :nodoc:
    protected def restore_from_reader(
      bytes : Bytes,
      pos : Int32,
      body_len : Int32,
      m_max0 : Int32,
      dim : Int32,
      node_count : Int32,
      live_count : Int32,
      entry_point : Int32,
      max_level : Int32,
    ) : Nil
      le = IO::ByteFormat::LittleEndian
      @m_max0 = m_max0
      @l0_stride = m_max0
      @dim = dim
      @dimension = dim > 0 ? dim : nil
      @live_count = live_count
      @entry_point = entry_point
      @max_level = max_level

      return if node_count == 0
      ensure_node_capacity(node_count, dim)

      @node_ids = Array(Int64).new(node_count)
      node_count.times do
        @node_ids << le.decode(Int64, bytes[pos, 8])
        pos += 8
      end

      @deleted = Array(Bool).new(node_count)
      @id_to_node = Hash(Int64, Int32).new(initial_capacity: live_count)
      node_count.times do |node|
        is_del = bytes[pos] != 0_u8
        pos += 1
        @deleted << is_del
        @id_to_node[@node_ids[node]] = node unless is_del
      end

      vec_floats = node_count.to_i64 * dim
      vec_byte_len = (vec_floats * 4).to_i32
      raise VectorDistance::Error.new("Truncated Hnsw::Index vectors") if pos + vec_byte_len > body_len
      {% if flag?(:big_endian) %}
        vec_floats.times do |i|
          @vec_buf[i] = le.decode(Float32, bytes[pos, 4])
          pos += 4
        end
      {% else %}
        @vec_buf.as(Pointer(UInt8)).copy_from(bytes.to_unsafe + pos, vec_byte_len)
        pos += vec_byte_len
      {% end %}

      vec_floats.times do |i|
        raise VectorDistance::Error.new("Corrupted Hnsw::Index vector contains non-finite value") unless @vec_buf[i].finite?
      end

      # Level-0 adjacency + cached distances
      node_count.times do |node|
        raise VectorDistance::Error.new("Truncated Hnsw::Index l0 count") if pos + 4 > body_len
        cnt = le.decode(Int32, bytes[pos, 4]); pos += 4
        raise VectorDistance::Error.new("Corrupted Hnsw::Index l0 count #{cnt}") if cnt < 0 || cnt > @l0_stride
        raise VectorDistance::Error.new("Truncated Hnsw::Index l0 edges") if pos + cnt * 8 > body_len
        @l0_counts[node] = cnt
        base = node.to_i64 * @l0_stride
        cnt.times do |k|
          nb = le.decode(Int32, bytes[pos, 4]); pos += 4
          dist = le.decode(Float32, bytes[pos, 4]); pos += 4
          raise VectorDistance::Error.new("Corrupted Hnsw::Index neighbor id #{nb}") if nb < 0 || nb >= node_count
          @l0_neighbors[base + k] = nb
          @l0_dists[base + k] = dist
        end
      end

      # Upper levels adjacency
      @upper_neighbors = Array(Array(Array(Int32))?).new(node_count)
      node_count.times do
        raise VectorDistance::Error.new("Truncated Hnsw::Index upper level count") if pos + 1 > body_len
        lvl_cnt = bytes[pos].to_i32; pos += 1
        if lvl_cnt == 0
          @upper_neighbors << nil
        else
          lvls = Array(Array(Int32)).new(lvl_cnt)
          lvl_cnt.times do
            raise VectorDistance::Error.new("Truncated Hnsw::Index upper edge count") if pos + 4 > body_len
            ecnt = le.decode(Int32, bytes[pos, 4]); pos += 4
            raise VectorDistance::Error.new("Corrupted Hnsw::Index upper edge count #{ecnt}") if ecnt < 0 || ecnt.to_u64 * 4_u64 > (body_len - pos).to_u64
            edges = Array(Int32).new(ecnt)
            ecnt.times do
              nb = le.decode(Int32, bytes[pos, 4]); pos += 4
              raise VectorDistance::Error.new("Corrupted Hnsw::Index upper neighbor id #{nb}") if nb < 0 || nb >= node_count
              edges << nb
            end
            lvls << edges
          end
          @upper_neighbors << lvls
        end
      end
    end

    @[AlwaysInline]
    private def acquire_scratch : {SearchScratch, Int32}
      loop do
        mask = @scratch_free_mask.get(:acquire)
        break if mask == 0_u64
        bit = mask & (0_u64 &- mask)
        idx = bit.trailing_zeros_count.to_i32
        _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
        return {@scratch_slots.to_unsafe[idx], idx} if ok
      end
      acquire_scratch_slow
    end

    @[NoInline]
    private def acquire_scratch_slow : {SearchScratch, Int32}
      @pool_mutex.synchronize do
        mask = @scratch_free_mask.get(:acquire)
        if mask != 0_u64
          bit = mask & (0_u64 &- mask)
          idx = bit.trailing_zeros_count.to_i32
          _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
          return {@scratch_slots.to_unsafe[idx], idx} if ok
        end
        s = SearchScratch.new(Math.max(@ef_construction, @ef_search) + 16)
        if @scratch_slots.size < 64
          idx = @scratch_slots.size
          @scratch_slots << s
          return {s, idx}
        end
        {s, -1}
      end
    end

    @[AlwaysInline]
    private def release_scratch(slot_idx : Int32) : Nil
      @scratch_free_mask.or(1_u64 << slot_idx, :release) if slot_idx >= 0
    end

    @[AlwaysInline]
    private def finalize_distance(raw : Float32) : Float64
      case @metric
      when VectorDistance::Metric::L2
        Math.sqrt(Math.max(0.0, raw.to_f64))
      when VectorDistance::Metric::Cosine
        raw.to_f64.clamp(0.0, 2.0)
      else
        raw.to_f64
      end
    end

    private def reset_graph_unlocked : Nil
      @id_to_node.clear
      @node_ids.clear
      @deleted.clear
      @upper_neighbors.clear
      @live_count = 0
      @entry_point = -1
      @max_level = -1
      if @node_cap > 0
        @l0_counts.clear(@node_cap)
      end
    end

    private def repair_entry_point_unlocked : Nil
      if @live_count == 0
        @entry_point = -1
        @max_level = -1
        return
      end
      best_node = -1
      best_level = -1
      @node_ids.size.times do |n|
        next if @deleted[n]
        lvl = @upper_neighbors[n].try(&.size) || 0
        if lvl > best_level
          best_level = lvl
          best_node = n
        end
      end
      @entry_point = best_node
      @max_level = best_level
    end

    private def add_unlocked(id : Int64, src_ptr : Pointer(Float32), src_len : Int32) : Nil
      dim = @dim
      if dim > 0
        unless src_len == dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{dim}, got #{src_len}")
        end
      else
        dim = src_len
        @dim = dim
        @dimension = dim
      end

      # If replacing an existing ID, tombstone the previous node first.
      if old_node = @id_to_node[id]?
        unless @deleted[old_node]
          @deleted[old_node] = true
          @live_count -= 1
        end
        if old_node == @entry_point
          repair_entry_point_unlocked
        end
      end

      new_node = @node_ids.size
      ensure_node_capacity(new_node + 1, dim)
      @write_scratch.ensure_capacity(new_node + 1, dim, @l0_stride)
      node_level = sample_level

      @node_ids << id
      @deleted << false
      @id_to_node[id] = new_node
      @live_count += 1

      dst = @vec_buf + new_node.to_i64 * dim
      if @metric.cosine?
        copy_normalized(src_ptr, dst, dim)
      else
        dst.copy_from(src_ptr, dim)
      end

      @l0_counts[new_node] = 0
      if node_level > 0
        @upper_neighbors << Array(Array(Int32)).new(node_level) { [] of Int32 }
      else
        @upper_neighbors << nil
      end

      if @entry_point < 0
        @entry_point = new_node
        @max_level = node_level
        return
      end

      qptr = dst
      curr = @entry_point
      curr_dist = distance_ptr_to_node(qptr, curr)

      # Phase 1: greedy descent on upper layers above `node_level`.
      lc = @max_level
      while lc > node_level
        curr, curr_dist = greedy_search_layer_upper(qptr, curr, curr_dist, lc)
        lc -= 1
      end

      # Phase 2: beam search & bidirectional linking from min(node_level, max_level) down to 1.
      top_connect = Math.min(node_level, @max_level)
      lc = top_connect
      while lc > 0
        candidates = search_layer_upper(qptr, curr, curr_dist, @ef_construction, lc, @write_scratch)
        unless candidates.empty?
          curr = candidates[0].node
          curr_dist = candidates[0].dist
        end

        select_neighbors_heuristic_into(candidates, @m)
        sel_count = @selected_len
        sel_ptr = @selected_buf
        sel_copy = Array(Int32).new(sel_count) { |i| sel_ptr[i].node }
        @upper_neighbors[new_node].not_nil![lc - 1] = sel_copy

        s_idx = 0
        while s_idx < sel_count
          nb = sel_copy.to_unsafe[s_idx]
          nb_edges = @upper_neighbors[nb].not_nil![lc - 1]
          nb_edges << new_node
          if nb_edges.size > @m
            @upper_neighbors[nb].not_nil![lc - 1] = shrink_upper_neighbors(nb, nb_edges, @m)
          end
          s_idx += 1
        end

        lc -= 1
      end

      # Level 0: flat contiguous neighbor table + cached distances (zero heap allocations).
      candidates0 = search_layer_l0(qptr, curr, curr_dist, @ef_construction, @write_scratch)
      select_neighbors_heuristic_into(candidates0, @m)

      sel0_count = @selected_len
      sel0_ptr = @selected_buf
      new_base = new_node.to_i64 * @l0_stride
      new_l0_dst = @l0_neighbors + new_base
      new_l0_dist_dst = @l0_dists + new_base
      k_idx = 0
      while k_idx < sel0_count
        c = sel0_ptr[k_idx]
        new_l0_dst[k_idx] = c.node
        new_l0_dist_dst[k_idx] = c.dist
        k_idx += 1
      end
      @l0_counts[new_node] = sel0_count

      s_idx = 0
      while s_idx < sel0_count
        nb = new_l0_dst[s_idx]
        nb_dist = new_l0_dist_dst[s_idx]
        nb_cnt = @l0_counts[nb]
        if nb_cnt < @m_max0
          nb_slot = nb.to_i64 * @l0_stride + nb_cnt
          @l0_neighbors[nb_slot] = new_node
          @l0_dists[nb_slot] = nb_dist
          @l0_counts[nb] = nb_cnt + 1
        else
          shrink_l0_neighbors(nb, new_node, nb_dist)
        end
        s_idx += 1
      end

      if node_level > @max_level
        @entry_point = new_node
        @max_level = node_level
      end
    end

    private def ensure_node_capacity(needed : Int32, dim : Int32) : Nil
      return if needed <= @node_cap

      if @node_cap == 0
        new_cap = Math.max(256, needed)
        @vec_buf = Pointer(Float32).malloc(new_cap.to_i64 * dim)
        @l0_neighbors = Pointer(Int32).malloc(new_cap.to_i64 * @l0_stride)
        @l0_dists = Pointer(Float32).malloc(new_cap.to_i64 * @l0_stride)
        @l0_counts = Pointer(Int32).malloc(new_cap, 0)
        @node_cap = new_cap
      else
        new_cap = @node_cap * 2
        new_cap = needed if new_cap < needed
        @vec_buf = @vec_buf.realloc(new_cap.to_i64 * dim)
        @l0_neighbors = @l0_neighbors.realloc(new_cap.to_i64 * @l0_stride)
        @l0_dists = @l0_dists.realloc(new_cap.to_i64 * @l0_stride)
        @l0_counts = @l0_counts.realloc(new_cap)
        (@l0_counts + @node_cap).clear(new_cap - @node_cap)
        @node_cap = new_cap
      end
    end

    @[AlwaysInline]
    private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      norm_sq = VectorDistance.norm_sq_f32_ptr(src, n).to_f64
      if norm_sq <= 0.0
        dst.clear(n)
        return
      end
      inv = (1.0 / Math.sqrt(norm_sq)).to_f32
      i = 0
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          inv_bits = inv.unsafe_as(UInt32)
          asm(
            "dup v4.4s, ${0:w}\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "mov x11, $3\n" \
            "1:\n" \
            "ldp q0, q1, [x9], #32\n" \
            "ldp q2, q3, [x9], #32\n" \
            "subs x11, x11, #1\n" \
            "fmul v0.4s, v0.4s, v4.4s\n" \
            "fmul v1.4s, v1.4s, v4.4s\n" \
            "fmul v2.4s, v2.4s, v4.4s\n" \
            "fmul v3.4s, v3.4s, v4.4s\n" \
            "stp q0, q1, [x10], #32\n" \
            "stp q2, q3, [x10], #32\n" \
            "b.ne 1b\n"
                  :
: "r"(inv_bits), "r"(src), "r"(dst), "r"(iters)
                  : "x9", "x10", "x11", "v0", "v1", "v2", "v3", "v4", "cc", "memory"
          )
          i = limit16
        end
      {% else %}
        limit = n & ~7
        while i < limit
          dst[i] = src[i] * inv
          dst[i + 1] = src[i + 1] * inv
          dst[i + 2] = src[i + 2] * inv
          dst[i + 3] = src[i + 3] * inv
          dst[i + 4] = src[i + 4] * inv
          dst[i + 5] = src[i + 5] * inv
          dst[i + 6] = src[i + 6] * inv
          dst[i + 7] = src[i + 7] * inv
          i += 8
        end
      {% end %}
      while i < n
        dst[i] = src[i] * inv
        i += 1
      end
    end

    @[AlwaysInline]
    private def sample_level : Int32
      u = @rng.next_float
      u = 1e-12 if u < 1e-12
      (-Math.log(u) * @m_l).to_i32
    end

    @[AlwaysInline]
    private def distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float32
      case @metric
      when VectorDistance::Metric::Cosine     then 1.0_f32 - VectorDistance.dot_product_f32_ptr(a, b, dim)
      when VectorDistance::Metric::L2         then VectorDistance.l2_squared_f32_ptr(a, b, dim)
      when VectorDistance::Metric::DotProduct then -VectorDistance.dot_product_f32_ptr(a, b, dim)
      when VectorDistance::Metric::L1         then VectorDistance.l1_distance_f32_ptr(a, b, dim)
      when VectorDistance::Metric::Hamming    then VectorDistance.hamming_distance_f32_ptr(a, b, dim)
      else                                         VectorDistance.chebyshev_distance_f32_ptr(a, b, dim)
      end
    end

    @[AlwaysInline]
    private def distance_ptr_to_node(qptr : Pointer(Float32), node : Int32) : Float32
      dim = @dim
      distance_ptrs(qptr, @vec_buf + node.to_i64 * dim, dim)
    end

    private def greedy_search_layer_upper(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      level : Int32,
    ) : {Int32, Float32}
      curr = entry
      curr_dist = entry_dist
      upper_idx = level - 1
      vec_buf = @vec_buf
      dim = @dim
      upper_ptr = @upper_neighbors.to_unsafe

      case @metric
      when VectorDistance::Metric::Cosine
        best_dot = 1.0_f32 - curr_dist
        loop do
          improved = false
          edges = upper_ptr[curr].not_nil!.to_unsafe[upper_idx]
          eptr = edges.to_unsafe
          ecnt = edges.size
          i = 0
          limit4 = ecnt & ~3
          while i < limit4
            n0 = eptr[i]
            n1 = eptr[i + 1]
            n2 = eptr[i + 2]
            n3 = eptr[i + 3]
            s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
              qptr,
              vec_buf + n0.to_i64 * dim,
              vec_buf + n1.to_i64 * dim,
              vec_buf + n2.to_i64 * dim,
              vec_buf + n3.to_i64 * dim,
              dim,
            )
            if s0 > best_dot
              best_dot = s0
              curr = n0
              improved = true
            end
            if s1 > best_dot
              best_dot = s1
              curr = n1
              improved = true
            end
            if s2 > best_dot
              best_dot = s2
              curr = n2
              improved = true
            end
            if s3 > best_dot
              best_dot = s3
              curr = n3
              improved = true
            end
            i += 4
          end
          while i < ecnt
            nb = eptr[i]
            s = VectorDistance.dot_product_f32_ptr(qptr, vec_buf + nb.to_i64 * dim, dim)
            if s > best_dot
              best_dot = s
              curr = nb
              improved = true
            end
            i += 1
          end
          break unless improved
        end
        {curr, 1.0_f32 - best_dot}
      when VectorDistance::Metric::L2
        loop do
          improved = false
          edges = upper_ptr[curr].not_nil!.to_unsafe[upper_idx]
          eptr = edges.to_unsafe
          ecnt = edges.size
          i = 0
          limit4 = ecnt & ~3
          while i < limit4
            n0 = eptr[i]
            n1 = eptr[i + 1]
            n2 = eptr[i + 2]
            n3 = eptr[i + 3]
            d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(
              qptr,
              vec_buf + n0.to_i64 * dim,
              vec_buf + n1.to_i64 * dim,
              vec_buf + n2.to_i64 * dim,
              vec_buf + n3.to_i64 * dim,
              dim,
            )
            if d0 < curr_dist
              curr_dist = d0
              curr = n0
              improved = true
            end
            if d1 < curr_dist
              curr_dist = d1
              curr = n1
              improved = true
            end
            if d2 < curr_dist
              curr_dist = d2
              curr = n2
              improved = true
            end
            if d3 < curr_dist
              curr_dist = d3
              curr = n3
              improved = true
            end
            i += 4
          end
          while i < ecnt
            nb = eptr[i]
            d = VectorDistance.l2_squared_f32_ptr(qptr, vec_buf + nb.to_i64 * dim, dim)
            if d < curr_dist
              curr_dist = d
              curr = nb
              improved = true
            end
            i += 1
          end
          break unless improved
        end
        {curr, curr_dist}
      else
        loop do
          improved = false
          edges = upper_ptr[curr].not_nil!.to_unsafe[upper_idx]
          eptr = edges.to_unsafe
          ecnt = edges.size
          i = 0
          while i < ecnt
            nb = eptr[i]
            d = distance_ptrs(qptr, vec_buf + nb.to_i64 * dim, dim)
            if d < curr_dist
              curr = nb
              curr_dist = d
              improved = true
            end
            i += 1
          end
          break unless improved
        end
        {curr, curr_dist}
      end
    end

    private def search_layer_upper(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      level : Int32,
      scratch : SearchScratch,
    ) : Slice(Candidate)
      case @metric
      when VectorDistance::Metric::Cosine
        search_layer_upper_impl(qptr, entry, entry_dist, ef, level, scratch) { |a, b, n| 1.0_f32 - VectorDistance.dot_product_f32_ptr(a, b, n) }
      when VectorDistance::Metric::L2
        search_layer_upper_impl(qptr, entry, entry_dist, ef, level, scratch) { |a, b, n| VectorDistance.l2_squared_f32_ptr(a, b, n) }
      when VectorDistance::Metric::DotProduct
        search_layer_upper_impl(qptr, entry, entry_dist, ef, level, scratch) { |a, b, n| -VectorDistance.dot_product_f32_ptr(a, b, n) }
      when VectorDistance::Metric::L1
        search_layer_upper_impl(qptr, entry, entry_dist, ef, level, scratch) { |a, b, n| VectorDistance.l1_distance_f32_ptr(a, b, n) }
      when VectorDistance::Metric::Hamming
        search_layer_upper_impl(qptr, entry, entry_dist, ef, level, scratch) { |a, b, n| VectorDistance.hamming_distance_f32_ptr(a, b, n) }
      else
        search_layer_upper_impl(qptr, entry, entry_dist, ef, level, scratch) { |a, b, n| VectorDistance.chebyshev_distance_f32_ptr(a, b, n) }
      end
    end

    @[AlwaysInline]
    private def search_layer_upper_impl(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      level : Int32,
      scratch : SearchScratch,
      & : Pointer(Float32), Pointer(Float32), Int32 -> Float32
    ) : Slice(Candidate)
      epoch = scratch.next_epoch(@node_ids.size)
      vis = scratch.visited
      vis[entry] = epoch

      entry_cand = Candidate.new(entry_dist, entry)
      candidates = scratch.cand_heap
      results = scratch.res_heap
      candidates.clear
      results.clear
      candidates.push(entry_cand)
      results.push(entry_cand)

      vec_buf = @vec_buf
      dim = @dim
      upper_idx = level - 1
      upper_ptr = @upper_neighbors.to_unsafe
      worst_dist = entry_dist

      while !candidates.empty?
        c = candidates.pop
        break if results.size >= ef && c.dist > worst_dist

        edges = upper_ptr[c.node].not_nil!.to_unsafe[upper_idx]
        eptr = edges.to_unsafe
        ecnt = edges.size
        i = 0
        while i < ecnt
          nb = eptr[i]
          i += 1
          next if vis[nb] == epoch
          vis[nb] = epoch

          d = yield qptr, vec_buf + nb.to_i64 * dim, dim
          if results.size < ef
            cand = Candidate.new(d, nb)
            candidates.push(cand)
            results.push(cand)
            worst_dist = results.peek.dist
          elsif d < worst_dist
            cand = Candidate.new(d, nb)
            candidates.push(cand)
            results.replace_top(cand)
            worst_dist = results.peek.dist
          end
        end
      end

      results.sort_ascending_in_place
    end

    private def search_layer_l0(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      scratch : SearchScratch,
    ) : Slice(Candidate)
      case @metric
      when VectorDistance::Metric::Cosine
        search_layer_l0_cosine(qptr, entry, entry_dist, ef, scratch)
      when VectorDistance::Metric::L2
        search_layer_l0_l2(qptr, entry, entry_dist, ef, scratch)
      when VectorDistance::Metric::DotProduct
        search_layer_l0_dot(qptr, entry, entry_dist, ef, scratch)
      when VectorDistance::Metric::L1
        search_layer_l0_impl(qptr, entry, entry_dist, ef, scratch) { |a, b, n| VectorDistance.l1_distance_f32_ptr(a, b, n) }
      when VectorDistance::Metric::Hamming
        search_layer_l0_impl(qptr, entry, entry_dist, ef, scratch) { |a, b, n| VectorDistance.hamming_distance_f32_ptr(a, b, n) }
      else
        search_layer_l0_impl(qptr, entry, entry_dist, ef, scratch) { |a, b, n| VectorDistance.chebyshev_distance_f32_ptr(a, b, n) }
      end
    end

    # Batched 4-way NEON level-0 search for Cosine (operates directly on raw dot product
    # `dot > min_dot` to skip `1.0 - dot` and heap work for rejected neighbors).
    private def search_layer_l0_cosine(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      scratch : SearchScratch,
    ) : Slice(Candidate)
      epoch = scratch.next_epoch(@node_ids.size)
      vis = scratch.visited
      vis[entry] = epoch

      entry_cand = Candidate.new(entry_dist, entry)
      candidates = scratch.cand_heap
      results = scratch.res_heap
      results.ensure_capacity(ef)
      candidates.clear
      results.clear
      candidates.push(entry_cand)
      results.push(entry_cand)

      vec_buf = @vec_buf
      dim = @dim
      l0_ptr = @l0_neighbors
      l0_cnt = @l0_counts
      stride = @l0_stride
      unvis = scratch.unvis_buf

      worst_dist = ef > 1 ? Float32::INFINITY : entry_dist
      min_dot = ef > 1 ? -Float32::INFINITY : (1.0_f32 - entry_dist)

      while !candidates.empty?
        c = candidates.pop
        break if c.dist > worst_dist

        c_node = c.node
        ecnt = l0_cnt[c_node]
        eptr = l0_ptr + c_node.to_i64 * stride

        ucnt = 0
        i = 0
        while i < ecnt
          nb = eptr[i]
          i += 1
          if vis[nb] != epoch
            vis[nb] = epoch
            unvis[ucnt] = nb
            ucnt += 1
          end
        end

        ui = 0
        ulimit4 = ucnt & ~3
        while ui < ulimit4
          n0 = unvis[ui]
          n1 = unvis[ui + 1]
          n2 = unvis[ui + 2]
          n3 = unvis[ui + 3]
          s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
            qptr,
            vec_buf + n0.to_i64 * dim,
            vec_buf + n1.to_i64 * dim,
            vec_buf + n2.to_i64 * dim,
            vec_buf + n3.to_i64 * dim,
            dim,
          )
          if s0 > min_dot
            d0 = 1.0_f32 - s0
            cand = Candidate.new(d0, n0)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = 1.0_f32 - worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = 1.0_f32 - worst_dist
            end
          end
          if s1 > min_dot
            d1 = 1.0_f32 - s1
            cand = Candidate.new(d1, n1)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = 1.0_f32 - worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = 1.0_f32 - worst_dist
            end
          end
          if s2 > min_dot
            d2 = 1.0_f32 - s2
            cand = Candidate.new(d2, n2)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = 1.0_f32 - worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = 1.0_f32 - worst_dist
            end
          end
          if s3 > min_dot
            d3 = 1.0_f32 - s3
            cand = Candidate.new(d3, n3)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = 1.0_f32 - worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = 1.0_f32 - worst_dist
            end
          end
          ui += 4
        end

        while ui < ucnt
          nb = unvis[ui]
          ui += 1
          s = VectorDistance.dot_product_f32_ptr(qptr, vec_buf + nb.to_i64 * dim, dim)
          if s > min_dot
            d = 1.0_f32 - s
            cand = Candidate.new(d, nb)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = 1.0_f32 - worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = 1.0_f32 - worst_dist
            end
          end
        end
      end

      results.sort_ascending_in_place
    end

    # Batched 4-way NEON level-0 search for L2 squared distance.
    private def search_layer_l0_l2(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      scratch : SearchScratch,
    ) : Slice(Candidate)
      epoch = scratch.next_epoch(@node_ids.size)
      vis = scratch.visited
      vis[entry] = epoch

      entry_cand = Candidate.new(entry_dist, entry)
      candidates = scratch.cand_heap
      results = scratch.res_heap
      results.ensure_capacity(ef)
      candidates.clear
      results.clear
      candidates.push(entry_cand)
      results.push(entry_cand)

      vec_buf = @vec_buf
      dim = @dim
      l0_ptr = @l0_neighbors
      l0_cnt = @l0_counts
      stride = @l0_stride
      unvis = scratch.unvis_buf

      worst_dist = ef > 1 ? Float32::INFINITY : entry_dist

      while !candidates.empty?
        c = candidates.pop
        break if c.dist > worst_dist

        c_node = c.node
        ecnt = l0_cnt[c_node]
        eptr = l0_ptr + c_node.to_i64 * stride

        ucnt = 0
        i = 0
        while i < ecnt
          nb = eptr[i]
          i += 1
          if vis[nb] != epoch
            vis[nb] = epoch
            unvis[ucnt] = nb
            ucnt += 1
          end
        end

        ui = 0
        ulimit4 = ucnt & ~3
        while ui < ulimit4
          n0 = unvis[ui]
          n1 = unvis[ui + 1]
          n2 = unvis[ui + 2]
          n3 = unvis[ui + 3]
          d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(
            qptr,
            vec_buf + n0.to_i64 * dim,
            vec_buf + n1.to_i64 * dim,
            vec_buf + n2.to_i64 * dim,
            vec_buf + n3.to_i64 * dim,
            dim,
          )
          if d0 < worst_dist
            cand = Candidate.new(d0, n0)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              worst_dist = results.peek.dist if results.size == ef
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
            end
          end
          if d1 < worst_dist
            cand = Candidate.new(d1, n1)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              worst_dist = results.peek.dist if results.size == ef
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
            end
          end
          if d2 < worst_dist
            cand = Candidate.new(d2, n2)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              worst_dist = results.peek.dist if results.size == ef
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
            end
          end
          if d3 < worst_dist
            cand = Candidate.new(d3, n3)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              worst_dist = results.peek.dist if results.size == ef
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
            end
          end
          ui += 4
        end

        while ui < ucnt
          nb = unvis[ui]
          ui += 1
          d = VectorDistance.l2_squared_f32_ptr(qptr, vec_buf + nb.to_i64 * dim, dim)
          if d < worst_dist
            cand = Candidate.new(d, nb)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              worst_dist = results.peek.dist if results.size == ef
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
            end
          end
        end
      end

      results.sort_ascending_in_place
    end

    # Batched 4-way NEON level-0 search for DotProduct (`dist = -dot`).
    private def search_layer_l0_dot(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      scratch : SearchScratch,
    ) : Slice(Candidate)
      epoch = scratch.next_epoch(@node_ids.size)
      vis = scratch.visited
      vis[entry] = epoch

      entry_cand = Candidate.new(entry_dist, entry)
      candidates = scratch.cand_heap
      results = scratch.res_heap
      results.ensure_capacity(ef)
      candidates.clear
      results.clear
      candidates.push(entry_cand)
      results.push(entry_cand)

      vec_buf = @vec_buf
      dim = @dim
      l0_ptr = @l0_neighbors
      l0_cnt = @l0_counts
      stride = @l0_stride
      unvis = scratch.unvis_buf

      worst_dist = ef > 1 ? Float32::INFINITY : entry_dist
      min_dot = ef > 1 ? -Float32::INFINITY : -entry_dist

      while !candidates.empty?
        c = candidates.pop
        break if c.dist > worst_dist

        c_node = c.node
        ecnt = l0_cnt[c_node]
        eptr = l0_ptr + c_node.to_i64 * stride

        ucnt = 0
        i = 0
        while i < ecnt
          nb = eptr[i]
          i += 1
          if vis[nb] != epoch
            vis[nb] = epoch
            unvis[ucnt] = nb
            ucnt += 1
          end
        end

        ui = 0
        ulimit4 = ucnt & ~3
        while ui < ulimit4
          n0 = unvis[ui]
          n1 = unvis[ui + 1]
          n2 = unvis[ui + 2]
          n3 = unvis[ui + 3]
          s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
            qptr,
            vec_buf + n0.to_i64 * dim,
            vec_buf + n1.to_i64 * dim,
            vec_buf + n2.to_i64 * dim,
            vec_buf + n3.to_i64 * dim,
            dim,
          )
          if s0 > min_dot
            cand = Candidate.new(-s0, n0)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = -worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = -worst_dist
            end
          end
          if s1 > min_dot
            cand = Candidate.new(-s1, n1)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = -worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = -worst_dist
            end
          end
          if s2 > min_dot
            cand = Candidate.new(-s2, n2)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = -worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = -worst_dist
            end
          end
          if s3 > min_dot
            cand = Candidate.new(-s3, n3)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = -worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = -worst_dist
            end
          end
          ui += 4
        end

        while ui < ucnt
          nb = unvis[ui]
          ui += 1
          s = VectorDistance.dot_product_f32_ptr(qptr, vec_buf + nb.to_i64 * dim, dim)
          if s > min_dot
            cand = Candidate.new(-s, nb)
            candidates.push(cand)
            if results.size < ef
              results.push(cand)
              if results.size == ef
                worst_dist = results.peek.dist
                min_dot = -worst_dist
              end
            else
              results.replace_top(cand)
              worst_dist = results.peek.dist
              min_dot = -worst_dist
            end
          end
        end
      end

      results.sort_ascending_in_place
    end

    @[AlwaysInline]
    private def search_layer_l0_impl(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      scratch : SearchScratch,
      & : Pointer(Float32), Pointer(Float32), Int32 -> Float32
    ) : Slice(Candidate)
      epoch = scratch.next_epoch(@node_ids.size)
      vis = scratch.visited
      vis[entry] = epoch

      entry_cand = Candidate.new(entry_dist, entry)
      candidates = scratch.cand_heap
      results = scratch.res_heap
      candidates.clear
      results.clear
      candidates.push(entry_cand)
      results.push(entry_cand)

      vec_buf = @vec_buf
      dim = @dim
      l0_ptr = @l0_neighbors
      l0_cnt = @l0_counts
      stride = @l0_stride
      worst_dist = entry_dist

      while !candidates.empty?
        c = candidates.pop
        break if results.size >= ef && c.dist > worst_dist

        c_node = c.node
        ecnt = l0_cnt[c_node]
        eptr = l0_ptr + c_node.to_i64 * stride
        i = 0
        while i < ecnt
          nb = eptr[i]
          i += 1
          next if vis[nb] == epoch
          vis[nb] = epoch

          d = yield qptr, vec_buf + nb.to_i64 * dim, dim
          if results.size < ef
            cand = Candidate.new(d, nb)
            candidates.push(cand)
            results.push(cand)
            worst_dist = results.peek.dist
          elsif d < worst_dist
            cand = Candidate.new(d, nb)
            candidates.push(cand)
            results.replace_top(cand)
            worst_dist = results.peek.dist
          end
        end
      end

      results.sort_ascending_in_place
    end

    private def search_layer_l0_filtered(
      qptr : Pointer(Float32),
      entry : Int32,
      entry_dist : Float32,
      ef : Int32,
      scratch : SearchScratch,
      &filter : Int64 -> Bool
    ) : Slice(Candidate)
      epoch = scratch.next_epoch(@node_ids.size)
      vis = scratch.visited
      vis[entry] = epoch

      candidates = scratch.cand_heap
      results = scratch.res_heap
      candidates.clear
      results.clear

      entry_cand = Candidate.new(entry_dist, entry)
      candidates.push(entry_cand)

      del_ptr = @deleted.to_unsafe
      ids_ptr = @node_ids.to_unsafe
      worst_dist = Float32::INFINITY

      if !del_ptr[entry] && yield(ids_ptr[entry])
        results.push(entry_cand)
        worst_dist = entry_dist
      end

      vec_buf = @vec_buf
      dim = @dim
      l0_ptr = @l0_neighbors
      l0_cnt = @l0_counts
      stride = @l0_stride

      while !candidates.empty?
        c = candidates.pop
        break if results.size >= ef && c.dist > worst_dist

        c_node = c.node
        ecnt = l0_cnt[c_node]
        eptr = l0_ptr + c_node.to_i64 * stride
        i = 0
        while i < ecnt
          nb = eptr[i]
          i += 1
          next if vis[nb] == epoch
          vis[nb] = epoch

          d = distance_ptrs(qptr, vec_buf + nb.to_i64 * dim, dim)
          if results.size < ef || d < worst_dist
            cand = Candidate.new(d, nb)
            candidates.push(cand)
            if !del_ptr[nb] && yield(ids_ptr[nb])
              if results.size < ef
                results.push(cand)
                worst_dist = results.peek.dist if results.size >= ef
              elsif d < worst_dist
                results.replace_top(cand)
                worst_dist = results.peek.dist
              end
            end
          end
        end
      end

      results.sort_ascending_in_place
    end

    # Algorithm 4 (SELECT-NEIGHBORS-HEURISTIC) with `keepPrunedConnections = true`
    # writing `{dist, node}` directly into `@selected_buf` (zero heap allocations).
    private def select_neighbors_heuristic_into(
      sorted_candidates : Slice(Candidate),
      max_m : Int32,
    ) : Nil
      c_len = sorted_candidates.size
      cptr = sorted_candidates.to_unsafe

      if max_m > @selected_cap
        @selected_cap = max_m + 4
        @selected_buf = @selected_buf.realloc(@selected_cap)
        @sel_vecs = @sel_vecs.realloc(@selected_cap)
      end
      if c_len > @pruned_cap
        @pruned_cap = c_len + 4
        @pruned_buf = @pruned_buf.realloc(@pruned_cap)
      end

      sel_buf = @selected_buf
      if c_len <= max_m
        sel_buf.copy_from(cptr, c_len)
        @selected_len = c_len
        return
      end

      case @metric
      when VectorDistance::Metric::Cosine
        select_heuristic_cosine(cptr, c_len, max_m)
      when VectorDistance::Metric::L2
        select_heuristic_l2(cptr, c_len, max_m)
      when VectorDistance::Metric::DotProduct
        select_heuristic_dot(cptr, c_len, max_m)
      when VectorDistance::Metric::L1
        select_heuristic_impl(cptr, c_len, max_m) { |a, b, n| VectorDistance.l1_distance_f32_ptr(a, b, n) }
      when VectorDistance::Metric::Hamming
        select_heuristic_impl(cptr, c_len, max_m) { |a, b, n| VectorDistance.hamming_distance_f32_ptr(a, b, n) }
      else
        select_heuristic_impl(cptr, c_len, max_m) { |a, b, n| VectorDistance.chebyshev_distance_f32_ptr(a, b, n) }
      end
    end

    private def select_heuristic_cosine(
      cptr : Pointer(Candidate),
      c_len : Int32,
      max_m : Int32,
    ) : Nil
      vec_buf = @vec_buf
      dim = @dim
      sel_buf = @selected_buf
      sel_vecs = @sel_vecs
      pruned = @pruned_buf
      sel_len = 0
      plen = 0

      ci = 0
      while ci < c_len && sel_len < max_m
        cand = cptr[ci]
        ci += 1

        min_dot = 1.0_f32 - cand.dist
        cand_vec = vec_buf + cand.node.to_i64 * dim

        good = true
        si = 0
        slimit4 = sel_len & ~3
        while si < slimit4
          s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
            cand_vec, sel_vecs[si], sel_vecs[si + 1], sel_vecs[si + 2], sel_vecs[si + 3], dim
          )
          if s0 > min_dot || s1 > min_dot || s2 > min_dot || s3 > min_dot
            good = false
            break
          end
          si += 4
        end
        if good
          while si < sel_len
            if VectorDistance.dot_product_f32_ptr(cand_vec, sel_vecs[si], dim) > min_dot
              good = false
              break
            end
            si += 1
          end
        end

        if good
          sel_buf[sel_len] = cand
          sel_vecs[sel_len] = cand_vec
          sel_len += 1
        else
          pruned[plen] = cand
          plen += 1
        end
      end

      pi = 0
      while sel_len < max_m && pi < plen
        sel_buf[sel_len] = pruned[pi]
        sel_len += 1
        pi += 1
      end
      @selected_len = sel_len
    end

    private def select_heuristic_l2(
      cptr : Pointer(Candidate),
      c_len : Int32,
      max_m : Int32,
    ) : Nil
      vec_buf = @vec_buf
      dim = @dim
      sel_buf = @selected_buf
      sel_vecs = @sel_vecs
      pruned = @pruned_buf
      sel_len = 0
      plen = 0

      ci = 0
      while ci < c_len && sel_len < max_m
        cand = cptr[ci]
        ci += 1

        cand_dist = cand.dist
        cand_vec = vec_buf + cand.node.to_i64 * dim

        good = true
        si = 0
        slimit4 = sel_len & ~3
        while si < slimit4
          d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(
            cand_vec, sel_vecs[si], sel_vecs[si + 1], sel_vecs[si + 2], sel_vecs[si + 3], dim
          )
          if d0 < cand_dist || d1 < cand_dist || d2 < cand_dist || d3 < cand_dist
            good = false
            break
          end
          si += 4
        end
        if good
          while si < sel_len
            if VectorDistance.l2_squared_f32_ptr(cand_vec, sel_vecs[si], dim) < cand_dist
              good = false
              break
            end
            si += 1
          end
        end

        if good
          sel_buf[sel_len] = cand
          sel_vecs[sel_len] = cand_vec
          sel_len += 1
        else
          pruned[plen] = cand
          plen += 1
        end
      end

      pi = 0
      while sel_len < max_m && pi < plen
        sel_buf[sel_len] = pruned[pi]
        sel_len += 1
        pi += 1
      end
      @selected_len = sel_len
    end

    private def select_heuristic_dot(
      cptr : Pointer(Candidate),
      c_len : Int32,
      max_m : Int32,
    ) : Nil
      vec_buf = @vec_buf
      dim = @dim
      sel_buf = @selected_buf
      sel_vecs = @sel_vecs
      pruned = @pruned_buf
      sel_len = 0
      plen = 0

      ci = 0
      while ci < c_len && sel_len < max_m
        cand = cptr[ci]
        ci += 1

        min_dot = -cand.dist
        cand_vec = vec_buf + cand.node.to_i64 * dim

        good = true
        si = 0
        slimit4 = sel_len & ~3
        while si < slimit4
          s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
            cand_vec, sel_vecs[si], sel_vecs[si + 1], sel_vecs[si + 2], sel_vecs[si + 3], dim
          )
          if s0 > min_dot || s1 > min_dot || s2 > min_dot || s3 > min_dot
            good = false
            break
          end
          si += 4
        end
        if good
          while si < sel_len
            if VectorDistance.dot_product_f32_ptr(cand_vec, sel_vecs[si], dim) > min_dot
              good = false
              break
            end
            si += 1
          end
        end

        if good
          sel_buf[sel_len] = cand
          sel_vecs[sel_len] = cand_vec
          sel_len += 1
        else
          pruned[plen] = cand
          plen += 1
        end
      end

      pi = 0
      while sel_len < max_m && pi < plen
        sel_buf[sel_len] = pruned[pi]
        sel_len += 1
        pi += 1
      end
      @selected_len = sel_len
    end

    @[AlwaysInline]
    private def select_heuristic_impl(
      cptr : Pointer(Candidate),
      c_len : Int32,
      max_m : Int32,
      & : Pointer(Float32), Pointer(Float32), Int32 -> Float32
    ) : Nil
      vec_buf = @vec_buf
      dim = @dim
      sel_buf = @selected_buf
      sel_vecs = @sel_vecs
      pruned = @pruned_buf
      sel_len = 0
      plen = 0

      ci = 0
      while ci < c_len && sel_len < max_m
        cand = cptr[ci]
        ci += 1

        cand_dist = cand.dist
        cand_vec = vec_buf + cand.node.to_i64 * dim

        good = true
        si = 0
        while si < sel_len
          if (yield cand_vec, sel_vecs[si], dim) < cand_dist
            good = false
            break
          end
          si += 1
        end

        if good
          sel_buf[sel_len] = cand
          sel_vecs[sel_len] = cand_vec
          sel_len += 1
        else
          pruned[plen] = cand
          plen += 1
        end
      end

      pi = 0
      while sel_len < max_m && pi < plen
        sel_buf[sel_len] = pruned[pi]
        sel_len += 1
        pi += 1
      end
      @selected_len = sel_len
    end

    private def shrink_l0_neighbors(node : Int32, new_neighbor : Int32, new_dist : Float32) : Nil
      base = node.to_i64 * @l0_stride
      eptr = @l0_neighbors + base
      dptr = @l0_dists + base
      cnt = @l0_counts[node]
      total = cnt + 1
      if total > @shrink_cap
        @shrink_cap = total + 4
        @shrink_buf = @shrink_buf.realloc(@shrink_cap)
      end
      buf = @shrink_buf

      i = 0
      while i < cnt
        buf[i] = Candidate.new(dptr[i], eptr[i])
        i += 1
      end
      buf[cnt] = Candidate.new(new_dist, new_neighbor)

      insertion_sort_candidates(buf, total)

      # Exact early-exit optimization for shrinking `max_m + 1 -> max_m` with `keepPrunedConnections = true`:
      # Whenever ANY already-selected candidate `sel` prunes `last = buf[max_m]` (i.e. `dist(last, sel) < last.dist`),
      # `last` is guaranteed to be the single dropped edge (either `selected` fills before `last`, or `last` becomes
      # the final element of `pruned`), so the kept set is identically `buf[0...max_m]`.
      max_m = @m_max0
      if total == max_m + 1 && (@metric.cosine? || @metric.l2? || @metric.dot_product?)
        if shrink_one_fast(buf, max_m)
          k = 0
          while k < max_m
            c = buf[k]
            eptr[k] = c.node
            dptr[k] = c.dist
            k += 1
          end
          @l0_counts[node] = max_m
          return
        end
      else
        select_neighbors_heuristic_into(Slice.new(buf, total), max_m)
      end

      sel_cnt = @selected_len
      sel_ptr = @selected_buf
      k = 0
      while k < sel_cnt
        c = sel_ptr[k]
        eptr[k] = c.node
        dptr[k] = c.dist
        k += 1
      end
      @l0_counts[node] = sel_cnt
    end

    # Runs exact Algorithm 4 heuristic for `max_m + 1 -> max_m` with early exit whenever
    # any selected neighbor proves `last = buf[max_m]` will be dropped.
    # Returns `true` if `buf[0...max_m]` is the exact kept set; otherwise populates `@selected_buf`.
    private def shrink_one_fast(cptr : Pointer(Candidate), max_m : Int32) : Bool
      if max_m > @selected_cap
        @selected_cap = max_m + 4
        @selected_buf = @selected_buf.realloc(@selected_cap)
        @sel_vecs = @sel_vecs.realloc(@selected_cap)
      end
      c_len = max_m + 1
      if c_len > @pruned_cap
        @pruned_cap = c_len + 4
        @pruned_buf = @pruned_buf.realloc(@pruned_cap)
      end

      vec_buf = @vec_buf
      dim = @dim
      last = cptr[max_m]
      last_vec = vec_buf + last.node.to_i64 * dim
      sel_buf = @selected_buf
      sel_vecs = @sel_vecs
      pruned = @pruned_buf
      sel_len = 0
      plen = 0

      if @metric.cosine?
        last_min_dot = 1.0_f32 - last.dist
        # c[0] is always selected; check immediately if c[0] prunes `last`!
        c0 = cptr[0]
        c0_vec = vec_buf + c0.node.to_i64 * dim
        return true if VectorDistance.dot_product_f32_ptr(last_vec, c0_vec, dim) > last_min_dot
        sel_buf[0] = c0
        sel_vecs[0] = c0_vec
        sel_len = 1

        ci = 1
        while ci < max_m
          cand = cptr[ci]
          ci += 1
          min_dot = 1.0_f32 - cand.dist
          cand_vec = vec_buf + cand.node.to_i64 * dim

          good = true
          si = 0
          slimit4 = sel_len & ~3
          while si < slimit4
            s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
              cand_vec, sel_vecs[si], sel_vecs[si + 1], sel_vecs[si + 2], sel_vecs[si + 3], dim
            )
            if s0 > min_dot || s1 > min_dot || s2 > min_dot || s3 > min_dot
              good = false
              break
            end
            si += 4
          end
          if good
            while si < sel_len
              if VectorDistance.dot_product_f32_ptr(cand_vec, sel_vecs[si], dim) > min_dot
                good = false
                break
              end
              si += 1
            end
          end

          if good
            return true if VectorDistance.dot_product_f32_ptr(last_vec, cand_vec, dim) > last_min_dot
            sel_buf[sel_len] = cand
            sel_vecs[sel_len] = cand_vec
            sel_len += 1
          else
            pruned[plen] = cand
            plen += 1
          end
        end

        # If we reached here, NO selected element pruned `last`!
        return true if sel_len >= max_m
        # `last` is good (unpruned by every element in `selected`), so keep `last` and drop `pruned[plen - 1]`.
        sel_buf[sel_len] = last
        sel_len += 1
        pi = 0
        while sel_len < max_m && pi < plen
          sel_buf[sel_len] = pruned[pi]
          sel_len += 1
          pi += 1
        end
        @selected_len = sel_len
        false
      elsif @metric.l2?
        last_dist = last.dist
        c0 = cptr[0]
        c0_vec = vec_buf + c0.node.to_i64 * dim
        return true if VectorDistance.l2_squared_f32_ptr(last_vec, c0_vec, dim) < last_dist
        sel_buf[0] = c0
        sel_vecs[0] = c0_vec
        sel_len = 1

        ci = 1
        while ci < max_m
          cand = cptr[ci]
          ci += 1
          cand_dist = cand.dist
          cand_vec = vec_buf + cand.node.to_i64 * dim

          good = true
          si = 0
          slimit4 = sel_len & ~3
          while si < slimit4
            d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(
              cand_vec, sel_vecs[si], sel_vecs[si + 1], sel_vecs[si + 2], sel_vecs[si + 3], dim
            )
            if d0 < cand_dist || d1 < cand_dist || d2 < cand_dist || d3 < cand_dist
              good = false
              break
            end
            si += 4
          end
          if good
            while si < sel_len
              if VectorDistance.l2_squared_f32_ptr(cand_vec, sel_vecs[si], dim) < cand_dist
                good = false
                break
              end
              si += 1
            end
          end

          if good
            return true if VectorDistance.l2_squared_f32_ptr(last_vec, cand_vec, dim) < last_dist
            sel_buf[sel_len] = cand
            sel_vecs[sel_len] = cand_vec
            sel_len += 1
          else
            pruned[plen] = cand
            plen += 1
          end
        end

        return true if sel_len >= max_m
        sel_buf[sel_len] = last
        sel_len += 1
        pi = 0
        while sel_len < max_m && pi < plen
          sel_buf[sel_len] = pruned[pi]
          sel_len += 1
          pi += 1
        end
        @selected_len = sel_len
        false
      else # DotProduct
        last_min_dot = -last.dist
        c0 = cptr[0]
        c0_vec = vec_buf + c0.node.to_i64 * dim
        return true if VectorDistance.dot_product_f32_ptr(last_vec, c0_vec, dim) > last_min_dot
        sel_buf[0] = c0
        sel_vecs[0] = c0_vec
        sel_len = 1

        ci = 1
        while ci < max_m
          cand = cptr[ci]
          ci += 1
          min_dot = -cand.dist
          cand_vec = vec_buf + cand.node.to_i64 * dim

          good = true
          si = 0
          slimit4 = sel_len & ~3
          while si < slimit4
            s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
              cand_vec, sel_vecs[si], sel_vecs[si + 1], sel_vecs[si + 2], sel_vecs[si + 3], dim
            )
            if s0 > min_dot || s1 > min_dot || s2 > min_dot || s3 > min_dot
              good = false
              break
            end
            si += 4
          end
          if good
            while si < sel_len
              if VectorDistance.dot_product_f32_ptr(cand_vec, sel_vecs[si], dim) > min_dot
                good = false
                break
              end
              si += 1
            end
          end

          if good
            return true if VectorDistance.dot_product_f32_ptr(last_vec, cand_vec, dim) > last_min_dot
            sel_buf[sel_len] = cand
            sel_vecs[sel_len] = cand_vec
            sel_len += 1
          else
            pruned[plen] = cand
            plen += 1
          end
        end

        return true if sel_len >= max_m
        sel_buf[sel_len] = last
        sel_len += 1
        pi = 0
        while sel_len < max_m && pi < plen
          sel_buf[sel_len] = pruned[pi]
          sel_len += 1
          pi += 1
        end
        @selected_len = sel_len
        false
      end
    end

    private def shrink_upper_neighbors(node : Int32, neighbors : Array(Int32), max_m : Int32) : Array(Int32)
      vec_buf = @vec_buf
      dim = @dim
      node_vec = vec_buf + node.to_i64 * dim
      nptr = neighbors.to_unsafe
      ncnt = neighbors.size
      if ncnt > @shrink_cap
        @shrink_cap = ncnt + 4
        @shrink_buf = @shrink_buf.realloc(@shrink_cap)
      end
      buf = @shrink_buf

      i = 0
      while i < ncnt
        nb = nptr[i]
        buf[i] = Candidate.new(distance_ptrs(node_vec, vec_buf + nb.to_i64 * dim, dim), nb)
        i += 1
      end

      insertion_sort_candidates(buf, ncnt)
      select_neighbors_heuristic_into(Slice.new(buf, ncnt), max_m)
      sel_ptr = @selected_buf
      Array(Int32).new(@selected_len) { |idx| sel_ptr[idx].node }
    end

    @[AlwaysInline]
    private def insertion_sort_candidates(ptr : Pointer(Candidate), n : Int32) : Nil
      i = 1
      while i < n
        key = ptr[i]
        kd = key.dist
        j = i - 1
        while j >= 0 && ptr[j].dist > kd
          ptr[j + 1] = ptr[j]
          j -= 1
        end
        ptr[j + 1] = key
        i += 1
      end
    end
  end
end
