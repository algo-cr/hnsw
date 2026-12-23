require "json"
require "../src/hnsw"

struct BenchResult
  include JSON::Serializable

  getter name : String
  getter iterations : Int32
  getter min_ms : Float64
  getter median_ms : Float64
  getter p95_ms : Float64
  getter ops_per_sec : Float64
  getter items_per_sec : Float64
  getter unit : String
  getter recall_at_10 : Float64?

  def initialize(
    @name : String,
    @iterations : Int32,
    @min_ms : Float64,
    @median_ms : Float64,
    @p95_ms : Float64,
    @ops_per_sec : Float64,
    @items_per_sec : Float64,
    @unit : String,
    @recall_at_10 : Float64? = nil,
  )
  end
end

struct BenchReport
  include JSON::Serializable

  getter shard : String
  getter benchmarks : Array(BenchResult)

  def initialize(@shard : String, @benchmarks : Array(BenchResult))
  end
end

def run_bench(
  name : String,
  items_per_iter : Int64,
  unit : String,
  warmup : Int32 = 2,
  iterations : Int32 = 10,
  recall_at_10 : Float64? = nil,
  &
) : BenchResult
  warmup.times { yield }

  samples = Array(Float64).new(iterations)
  iterations.times do
    t0 = Time.instant
    yield
    samples << (Time.instant - t0).total_milliseconds
  end

  samples.sort!
  min_ms = samples.first
  median_ms = if samples.size.odd?
                samples[samples.size // 2]
              else
                (samples[samples.size // 2 - 1] + samples[samples.size // 2]) / 2.0
              end
  p95_idx = Math.min(samples.size - 1, ((samples.size - 1) * 0.95).ceil.to_i)
  p95_ms = samples[p95_idx]

  safe_median = median_ms > 0.0 ? median_ms : 1e-6
  ops_per_sec = 1000.0 / safe_median
  items_per_sec = items_per_iter.to_f64 * ops_per_sec

  BenchResult.new(
    name: name,
    iterations: iterations,
    min_ms: min_ms.round(3),
    median_ms: median_ms.round(3),
    p95_ms: p95_ms.round(3),
    ops_per_sec: ops_per_sec.round(1),
    items_per_sec: items_per_sec.round(1),
    unit: unit,
    recall_at_10: recall_at_10.try(&.round(4)),
  )
end

def emit_report(report : BenchReport, json_mode : Bool) : Nil
  if json_mode
    puts report.to_json
  else
    puts "Benchmark Report: #{report.shard}"
    puts sprintf("%-32s %5s %9s %9s %9s %14s %-10s %9s",
      "Name", "Iters", "Min(ms)", "Med(ms)", "P95(ms)", "Throughput", "Unit", "Recall@10")
    puts "-" * 109
    report.benchmarks.each do |b|
      rec = if r = b.recall_at_10
              sprintf("%8.2f%%", r * 100.0)
            else
              "        -"
            end
      puts sprintf("%-32s %5d %9.3f %9.3f %9.3f %14.1f %-10s %9s",
        b.name, b.iterations, b.min_ms, b.median_ms, b.p95_ms, b.items_per_sec, b.unit, rec)
    end
  end
end

def make_clustered_dataset(
  num_vecs : Int32,
  num_queries : Int32,
  dims : Int32,
  clusters : Int32,
  seed : UInt64,
) : {Array(Array(Float32)), Array(Array(Float32))}
  rng = Random::PCG32.new(seed)
  centers = Array(Array(Float32)).new(clusters) do
    Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
  end

  vectors = Array(Array(Float32)).new(num_vecs) do |i|
    center = centers[i % clusters]
    Array(Float32).new(dims) do |d|
      (center[d].to_f64 + (rng.next_float - 0.5) * 0.35).to_f32
    end
  end

  queries = Array(Array(Float32)).new(num_queries) do |i|
    center = centers[i % clusters]
    Array(Float32).new(dims) do |d|
      (center[d].to_f64 + (rng.next_float - 0.5) * 0.35).to_f32
    end
  end

  {vectors, queries}
end

def compute_ground_truth(
  vectors : Array(Array(Float32)),
  queries : Array(Array(Float32)),
  metric : Hnsw::Metric,
  k : Int32 = 10,
) : Array(Set(Int64))
  queries.map do |q|
    scored = Array({Int64, Float64}).new(vectors.size) do |i|
      {i.to_i64, VectorDistance.distance(metric, q, vectors[i])}
    end
    scored.sort! do |a, b|
      cmp = (a[1] <=> b[1]) || 0
      cmp != 0 ? cmp : a[0] <=> b[0]
    end
    scored.first(k).map(&.[0]).to_set
  end
end

def measure_recall_at_10(
  ground_truth : Array(Set(Int64)),
  queries : Array(Array(Float32)),
  & : Array(Float32) -> Array({Int64, Float64})
) : Float64
  hits = 0
  total = 0
  queries.each_with_index do |q, i|
    res = yield q
    truth = ground_truth[i]
    res.each { |id, _| hits += 1 if truth.includes?(id) }
    total += truth.size
  end
  hits.to_f64 / total.to_f64
end

json_mode = ARGV.includes?("--json")
results = [] of BenchResult
sink = 0.0

num_vecs = 2_000
num_queries = 500
dims = 128
vectors, queries = make_clustered_dataset(num_vecs, num_queries, dims, clusters: 24, seed: 101_u64)

# --- 1. Cosine: Build & Search (2k x 128d) ---
cosine_truth = compute_ground_truth(vectors, queries, Hnsw::Metric::Cosine, 10)
cosine_ref : Hnsw::Index? = nil
results << run_bench("hnsw_cosine_build_2k_128d", num_vecs.to_i64, "vecs/s", warmup: 1, iterations: 5) do
  index = Hnsw::Index.new(
    metric: Hnsw::Metric::Cosine,
    m: 16,
    ef_construction: 64,
    ef_search: 48,
    seed: 42_u64,
  )
  vectors.each_with_index { |vec, i| index.add(i.to_i64, vec) }
  sink += index.size.to_f64
  cosine_ref = index
end

cosine_idx = cosine_ref.not_nil!
cosine_recall = measure_recall_at_10(cosine_truth, queries) { |q| cosine_idx.search(q, 10) }
results << run_bench("hnsw_cosine_search_2k_128d", num_queries.to_i64, "queries/s", warmup: 2, iterations: 10, recall_at_10: cosine_recall) do
  acc = 0_i64
  queries.each do |q|
    hits = cosine_idx.search(q, 10)
    acc += hits[0][0]
  end
  sink += acc.to_f64
end

# --- 2. L2: Build & Search (2k x 128d) ---
l2_truth = compute_ground_truth(vectors, queries, Hnsw::Metric::L2, 10)
l2_ref : Hnsw::Index? = nil
results << run_bench("hnsw_l2_build_2k_128d", num_vecs.to_i64, "vecs/s", warmup: 1, iterations: 5) do
  index = Hnsw::Index.new(
    metric: Hnsw::Metric::L2,
    m: 16,
    ef_construction: 64,
    ef_search: 48,
    seed: 42_u64,
  )
  vectors.each_with_index { |vec, i| index.add(i.to_i64, vec) }
  sink += index.size.to_f64
  l2_ref = index
end

l2_idx = l2_ref.not_nil!
l2_recall = measure_recall_at_10(l2_truth, queries) { |q| l2_idx.search(q, 10) }
results << run_bench("hnsw_l2_search_2k_128d", num_queries.to_i64, "queries/s", warmup: 2, iterations: 10, recall_at_10: l2_recall) do
  acc = 0_i64
  queries.each do |q|
    hits = l2_idx.search(q, 10)
    acc += hits[0][0]
  end
  sink += acc.to_f64
end

raise "Unexpected sink" if sink.nan?
emit_report(BenchReport.new("hnsw", results), json_mode)
