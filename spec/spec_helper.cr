require "spec"
require "../src/hnsw"

def make_clustered_vectors(
  count : Int32,
  dims : Int32,
  clusters : Int32,
  seed : UInt64,
) : Array(Array(Float32))
  rng = Random::PCG32.new(seed)
  centers = Array(Array(Float32)).new(clusters) do
    Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
  end

  Array(Array(Float32)).new(count) do |i|
    if i < (count * 4) // 5
      center = centers[i % clusters]
      Array(Float32).new(dims) do |d|
        (center[d].to_f64 + (rng.next_float - 0.5) * 0.35).to_f32
      end
    else
      Array(Float32).new(dims) { (rng.next_float * 2.0 - 1.0).to_f32 }
    end
  end
end

def brute_force_top_k(
  vectors : Array(Array(Float32)),
  query : Array(Float32),
  metric : Hnsw::Metric,
  k : Int32,
) : Array({Int64, Float64})
  scored = Array({Int64, Float64}).new(vectors.size) do |i|
    {i.to_i64, VectorDistance.distance(metric, query, vectors[i])}
  end
  scored.sort! do |a, b|
    cmp = (a[1] <=> b[1]) || 0
    cmp != 0 ? cmp : a[0] <=> b[0]
  end
  scored.first(k)
end

def brute_force_top_k(
  vectors : Array(Array(Float32)),
  query : Array(Float32),
  metric : Hnsw::Metric,
  k : Int32,
  &filter : Int64 -> Bool
) : Array({Int64, Float64})
  scored = [] of {Int64, Float64}
  vectors.each_with_index do |v, i|
    id = i.to_i64
    next unless yield id
    scored << {id, VectorDistance.distance(metric, query, v)}
  end
  scored.sort! do |a, b|
    cmp = (a[1] <=> b[1]) || 0
    cmp != 0 ? cmp : a[0] <=> b[0]
  end
  scored.first(k)
end
