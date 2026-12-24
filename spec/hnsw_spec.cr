require "./spec_helper"

describe Hnsw::Index do
  it "exposes module constants and aliases cleanly" do
    Hnsw::VERSION.should eq("1.0.0")
    (Hnsw::Error == VectorDistance::Error).should be_true
    (Hnsw::Metric == VectorDistance::Metric).should be_true
    (Hnsw::HnswIndex == Hnsw::Index).should be_true
  end

  it "achieves >95% top-10 recall on 500 clustered/random 32-dim vectors with Cosine metric" do
    vectors = make_clustered_vectors(500, 32, clusters: 12, seed: 101_u64)
    index = Hnsw::Index.new(
      metric: Hnsw::Metric::Cosine,
      m: 16,
      ef_construction: 120,
      ef_search: 64,
      seed: 42_u64
    )

    vectors.each_with_index { |vec, i| index.add(i.to_i64, vec) }
    index.size.should eq(500)
    index.dimension.should eq(32)

    queries = make_clustered_vectors(30, 32, clusters: 12, seed: 999_u64)
    hits = 0
    total = 0

    queries.each do |q|
      exact = brute_force_top_k(vectors, q, Hnsw::Metric::Cosine, 10)
      approx = index.search(q, 10)
      approx.size.should eq(10)

      (1...approx.size).each do |i|
        approx[i - 1][1].should be <= approx[i][1] + 1e-12
      end

      exact_ids = exact.map(&.[0]).to_set
      approx.each { |id, _| hits += 1 if exact_ids.includes?(id) }
      total += 10
    end

    recall = hits.to_f64 / total.to_f64
    recall.should be > 0.95
  end

  it "achieves >95% top-10 recall on 500 clustered/random 32-dim vectors with L2 metric" do
    vectors = make_clustered_vectors(500, 32, clusters: 10, seed: 202_u64)
    index = Hnsw::Index.new(
      metric: Hnsw::Metric::L2,
      m: 16,
      ef_construction: 120,
      ef_search: 64,
      seed: 7_u64
    )

    vectors.each_with_index { |vec, i| index.add(i.to_i64, vec) }
    index.size.should eq(500)
    index.dimension.should eq(32)

    queries = make_clustered_vectors(30, 32, clusters: 10, seed: 777_u64)
    hits = 0
    total = 0

    queries.each do |q|
      exact = brute_force_top_k(vectors, q, Hnsw::Metric::L2, 10)
      approx = index.search(q, 10)
      approx.size.should eq(10)

      exact_ids = exact.map(&.[0]).to_set
      approx.each { |id, _| hits += 1 if exact_ids.includes?(id) }
      total += 10
    end

    recall = hits.to_f64 / total.to_f64
    recall.should be > 0.95
  end

  it "supports DotProduct/InnerProduct, L1/Manhattan, Hamming, and Chebyshev metrics" do
    dot_idx = Hnsw::Index.new(metric: Hnsw::Metric::InnerProduct, seed: 1_u64)
    dot_idx.add(1_i64, [1.0_f32, 0.0_f32])
    dot_idx.add(2_i64, [5.0_f32, 0.0_f32])
    dot_idx.add(3_i64, [-2.0_f32, 0.0_f32])

    dot_hits = dot_idx.search([1.0_f32, 0.0_f32], 3)
    dot_hits.map(&.[0]).should eq([2_i64, 1_i64, 3_i64])
    dot_hits[0][1].should be_close(-5.0, 1e-6)

    l1_idx = Hnsw::Index.new(metric: Hnsw::Metric::Manhattan, seed: 1_u64)
    l1_idx.add(10_i64, [0.0_f32, 0.0_f32])
    l1_idx.add(20_i64, [1.0_f32, 1.0_f32])
    l1_idx.add(30_i64, [0.2_f32, 0.3_f32])

    l1_hits = l1_idx.search([0.0_f32, 0.0_f32], 2)
    l1_hits.map(&.[0]).should eq([10_i64, 30_i64])
    l1_hits[1][1].should be_close(0.5, 1e-6)

    ham_idx = Hnsw::Index.new(metric: Hnsw::Metric::Hamming, seed: 1_u64)
    ham_idx.add(1_i64, [1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32])
    ham_idx.add(2_i64, [1.0_f32, 1.0_f32, 1.0_f32, 0.0_f32])
    ham_idx.add(3_i64, [0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32])
    ham_idx.search([1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32], 3).map(&.[0]).should eq([1_i64, 2_i64, 3_i64])

    cheb_idx = Hnsw::Index.new(metric: Hnsw::Metric::Chebyshev, seed: 1_u64)
    cheb_idx.add(1_i64, [0.0_f32, 0.0_f32])
    cheb_idx.add(2_i64, [1.0_f32, 1.0_f32])
    cheb_idx.add(3_i64, [0.0_f32, 5.0_f32])
    cheb_res = cheb_idx.search([0.0_f32, 0.0_f32], 3)
    cheb_res.map(&.[0]).should eq([1_i64, 2_i64, 3_i64])
    cheb_res[1][1].should be_close(1.0, 1e-6)
    cheb_res[2][1].should be_close(5.0, 1e-6)
  end

  it "supports soft tombstone delete, replacement, entry-point repair, and compact!" do
    vectors = make_clustered_vectors(200, 16, clusters: 6, seed: 55_u64)
    index = Hnsw::Index.new(metric: Hnsw::Metric::L2, m: 8, ef_construction: 64, ef_search: 40, seed: 7_u64)

    vectors.each_with_index do |v, i|
      index.add(i.to_i64, v)
    end

    # Replace an existing ID cleanly
    index.add(199_i64, vectors[199])
    index.size.should eq(200)

    # Delete 120 vectors (deleting the entry point multiple times)
    120.times do |i|
      index.delete(i.to_i64).should be_true
    end
    index.delete(0_i64).should be_false
    index.delete(99_999_i64).should be_false
    index.size.should eq(80)
    index.total_nodes.should eq(201)

    q = vectors[150]
    index.search(q, 5).first[0].should eq(150_i64)

    # Compact reclaims all tombstones and preserves >95% recall@10
    index.compact!
    index.size.should eq(80)
    index.total_nodes.should eq(80)

    hits = 0
    total = 0
    20.times do |qi|
      qv = vectors[120 + qi * 3]
      exact = brute_force_top_k(vectors, qv, Hnsw::Metric::L2, 10) { |id| id >= 120_i64 }.map(&.[0]).to_set
      approx = index.search(qv, 10)
      approx.size.should eq(10)
      approx.each { |id, _| hits += 1 if exact.includes?(id) }
      total += 10
    end
    (hits.to_f64 / total.to_f64).should be > 0.95

    # Deleting every remaining vector + compacting leaves a clean empty index
    (120...200).each { |i| index.delete(i.to_i64).should be_true }
    index.empty?.should be_true
    index.compact!
    index.total_nodes.should eq(0)
    index.search(vectors[0], 5).should be_empty
  end

  it "supports selective predicate filtering" do
    vectors = make_clustered_vectors(300, 16, clusters: 8, seed: 91_u64)
    hnsw = Hnsw::Index.new(metric: Hnsw::Metric::Cosine, m: 12, ef_construction: 80, ef_search: 64, seed: 3_u64)

    vectors.each_with_index do |v, i|
      hnsw.add(i.to_i64, v)
    end

    q = vectors[0]
    exact = brute_force_top_k(vectors, q, Hnsw::Metric::Cosine, 10) { |id| id % 10 == 0 }
    approx = hnsw.search(q, 10) { |id| id % 10 == 0 }
    approx.size.should eq(10)
    approx.all? { |id, _| id % 10 == 0 }.should be_true
    overlap = approx.count { |id, _| exact.any? { |eid, _| eid == id } }
    (overlap.to_f64 / 10.0).should be >= 0.9

    # Deleted IDs are excluded even if they satisfy the predicate
    hnsw.delete(0_i64).should be_true
    after_del = hnsw.search(q, 10) { |id| id % 10 == 0 }
    after_del.any? { |id, _| id == 0_i64 }.should be_false

    # Filter matching nothing returns empty array
    hnsw.search(q, 5) { |_id| false }.should be_empty
  end

  it "round-trips binary persistence (IO, Bytes, file path) and rejects corrupted payloads" do
    vectors = make_clustered_vectors(250, 24, clusters: 8, seed: 71_u64)
    index = Hnsw::Index.new(metric: Hnsw::Metric::Cosine, m: 12, ef_construction: 64, ef_search: 40, seed: 19_u64)
    vectors.each_with_index { |v, i| index.add(i.to_i64, v) }
    index.delete(5_i64)
    index.delete(10_i64)

    # IO round-trip
    io = IO::Memory.new
    index.save(io)
    raw = io.to_slice.dup
    io.rewind
    restored = Hnsw::Index.load(io)

    restored.size.should eq(index.size)
    restored.dimension.should eq(24)
    restored.metric.should eq(Hnsw::Metric::Cosine)
    restored.contains?(5_i64).should be_false
    restored.contains?(6_i64).should be_true

    10.times do |qi|
      q = vectors[qi * 17]
      restored.search(q, 10).should eq(index.search(q, 10))
    end

    # File path round-trip
    tmp_path = "/tmp/hnsw_index_test_#{Process.pid}.vhns"
    begin
      index.save(tmp_path)
      from_file = Hnsw::Index.load(tmp_path)
      from_file.search(vectors[0], 10).should eq(index.search(vectors[0], 10))
    ensure
      File.delete?(tmp_path)
    end

    # Empty index round-trip
    empty_idx = Hnsw::Index.new(metric: Hnsw::Metric::L2)
    empty_restored = Hnsw::Index.from_bytes(empty_idx.to_bytes)
    empty_restored.empty?.should be_true
    empty_restored.dimension.should be_nil
    empty_restored.metric.should eq(Hnsw::Metric::L2)

    # Truncated payload rejection
    expect_raises(Hnsw::Error, /too short/) do
      Hnsw::Index.from_bytes(Bytes[1, 2, 3])
    end

    # CRC32 tamper detection
    tampered = raw.dup
    tampered[tampered.size // 2] ^= 0xFF_u8
    expect_raises(Hnsw::Error, /CRC32/) do
      Hnsw::Index.from_bytes(tampered)
    end

    # Bad magic header (with recomputed valid CRC32)
    bad_magic = empty_idx.to_bytes.dup
    bad_magic[0] = 'X'.ord.to_u8
    new_crc = Digest::CRC32.checksum(bad_magic[0, bad_magic.size - 4])
    IO::ByteFormat::LittleEndian.encode(new_crc, bad_magic[bad_magic.size - 4, 4])
    expect_raises(Hnsw::Error, /magic/) do
      Hnsw::Index.from_bytes(bad_magic)
    end

    # Unsupported format version (with recomputed valid CRC32)
    bad_ver = empty_idx.to_bytes.dup
    IO::ByteFormat::LittleEndian.encode(99_u16, bad_ver[4, 2])
    ver_crc = Digest::CRC32.checksum(bad_ver[0, bad_ver.size - 4])
    IO::ByteFormat::LittleEndian.encode(ver_crc, bad_ver[bad_ver.size - 4, 4])
    expect_raises(Hnsw::Error, /version/) do
      Hnsw::Index.from_bytes(bad_ver)
    end

    # Unknown metric value (with recomputed valid CRC32)
    bad_metric = empty_idx.to_bytes.dup
    bad_metric[6] = 250_u8
    metric_crc = Digest::CRC32.checksum(bad_metric[0, bad_metric.size - 4])
    IO::ByteFormat::LittleEndian.encode(metric_crc, bad_metric[bad_metric.size - 4, 4])
    expect_raises(Hnsw::Error, /metric/) do
      Hnsw::Index.from_bytes(bad_metric)
    end
  end

  it "handles edge cases: empty index, k=0, k>size, Slice inputs, dimension mismatch, NaN/Inf, zero-norm, and invalid params" do
    # Invalid constructor parameters
    expect_raises(ArgumentError) { Hnsw::Index.new(m: 1) }
    expect_raises(ArgumentError) { Hnsw::Index.new(ef_construction: 0) }
    expect_raises(ArgumentError) { Hnsw::Index.new(ef_search: 0) }

    # Empty index behavior
    idx = Hnsw::Index.new(metric: Hnsw::Metric::Cosine, seed: 42_u64)
    idx.empty?.should be_true
    idx.size.should eq(0)
    idx.dimension.should be_nil
    idx.contains?(1_i64).should be_false
    idx.search([1.0_f32, 0.0_f32], 5).should be_empty
    idx.search([1.0_f32, 0.0_f32], 5) { |_id| true }.should be_empty

    # Empty vector rejection
    expect_raises(ArgumentError, /empty vector/) do
      idx.add(1_i64, [] of Float32)
    end

    # Add via Array and Slice(Float32)
    v1 = [1.0_f32, 0.0_f32, 0.0_f32]
    v2 = Slice[0.0_f32, 1.0_f32, 0.0_f32]
    v3 = [0.0_f32, 0.0_f32, 0.0_f32] # zero-norm vector
    idx.add(1_i64, v1)
    idx.add(2_i64, v2)
    idx.add(3_i64, v3)
    idx.size.should eq(3)
    idx.dimension.should eq(3)

    # k <= 0
    idx.search(v1, 0).should be_empty
    idx.search(v1, -3).should be_empty
    idx.search(v1, 0) { |_id| true }.should be_empty

    # k > size returns all live items
    all_hits = idx.search(v1, 50)
    all_hits.size.should eq(3)
    all_hits[0][0].should eq(1_i64)
    all_hits[0][1].should be_close(0.0, 1e-6)

    # Zero-norm query under Cosine returns finite distances (~1.0)
    zero_hits = idx.search(v3, 3)
    zero_hits.size.should eq(3)
    zero_hits.each do |_, dist|
      dist.finite?.should be_true
      dist.should be_close(1.0, 1e-6)
    end

    # Zero-norm vector under L2 has distance 0 to itself
    l2_idx = Hnsw::Index.new(metric: Hnsw::Metric::L2)
    l2_idx.add(10_i64, [0.0_f32, 0.0_f32, 0.0_f32])
    l2_idx.add(20_i64, [3.0_f32, 4.0_f32, 0.0_f32])
    l2_hits = l2_idx.search([0.0_f32, 0.0_f32, 0.0_f32], 2)
    l2_hits[0][0].should eq(10_i64)
    l2_hits[0][1].should be_close(0.0, 1e-6)
    l2_hits[1][0].should eq(20_i64)
    l2_hits[1][1].should be_close(5.0, 1e-5)

    # Dimension mismatch on add and search (unfiltered & filtered)
    expect_raises(ArgumentError, /dimension mismatch/) do
      idx.add(4_i64, [1.0_f32, 2.0_f32])
    end
    expect_raises(ArgumentError, /dimension mismatch/) do
      idx.search([1.0_f32, 2.0_f32], 2)
    end
    expect_raises(ArgumentError, /dimension mismatch/) do
      idx.search([1.0_f32, 2.0_f32], 2) { |_id| true }
    end

    # NaN / Inf rejection on add and search (unfiltered & filtered)
    expect_raises(ArgumentError, /non-finite/) do
      idx.add(5_i64, [Float32::NAN, 0.0_f32, 0.0_f32])
    end
    expect_raises(ArgumentError, /non-finite/) do
      idx.add(6_i64, [Float32::INFINITY, 0.0_f32, 0.0_f32])
    end
    expect_raises(ArgumentError, /non-finite/) do
      idx.add(7_i64, [-Float32::INFINITY, 0.0_f32, 0.0_f32])
    end
    expect_raises(ArgumentError, /non-finite/) do
      idx.search([Float32::NAN, 0.0_f32, 0.0_f32], 2)
    end
    expect_raises(ArgumentError, /non-finite/) do
      idx.search([0.0_f32, Float32::INFINITY, 0.0_f32], 2) { |_id| true }
    end

    # Custom ef override and ef_search property
    idx.ef_search = 32
    idx.ef_search.should eq(32)
    idx.search(Slice[1.0_f32, 0.0_f32, 0.0_f32], 2, ef: 16).first[0].should eq(1_i64)
  end

  it "handles concurrent multi-fiber reads and mixed writes safely" do
    vectors = make_clustered_vectors(600, 32, clusters: 12, seed: 303_u64)
    queries = make_clustered_vectors(40, 32, clusters: 12, seed: 808_u64)

    index = Hnsw::Index.new(
      metric: Hnsw::Metric::Cosine,
      m: 12,
      ef_construction: 80,
      ef_search: 48,
      seed: 42_u64
    )
    vectors.each_with_index { |v, i| index.add(i.to_i64, v) }

    expected = queries.map { |q| index.search(q, 10) }

    {% if flag?(:execution_context) %}
      ctx = Fiber::ExecutionContext::Parallel.new("hnsw-read-stress", maximum: 4)
      done = Channel(Bool).new(8)
      8.times do
        ctx.spawn do
          ok = true
          queries.each_with_index do |q, qi|
            actual = index.search(q, 10)
            if actual.size != 10 || actual.map(&.[0]) != expected[qi].map(&.[0])
              ok = false
              break
            end
          end
          done.send(ok)
        end
      end
      8.times { done.receive.should be_true }

      mixed_done = Channel(Nil).new(5)
      4.times do
        ctx.spawn do
          30.times do |i|
            res = index.search(queries[i % queries.size], 5)
            res.size.should be <= 5
          end
          mixed_done.send(nil)
        end
      end
      ctx.spawn do
        50.times do |i|
          id = (10_000 + i).to_i64
          index.add(id, vectors[i])
          index.delete(id) if i.even?
        end
        mixed_done.send(nil)
      end
      5.times { mixed_done.receive }
      index.size.should eq(625)
    {% else %}
      done = Channel(Bool).new(8)
      8.times do
        spawn do
          ok = true
          queries.each_with_index do |q, qi|
            actual = index.search(q, 10)
            if actual.size != 10 || actual.map(&.[0]) != expected[qi].map(&.[0])
              ok = false
              break
            end
            Fiber.yield
          end
          done.send(ok)
        end
      end
      8.times { done.receive.should be_true }

      mixed_done = Channel(Nil).new(5)
      4.times do
        spawn do
          30.times do |i|
            res = index.search(queries[i % queries.size], 5)
            res.size.should be <= 5
            Fiber.yield
          end
          mixed_done.send(nil)
        end
      end
      spawn do
        50.times do |i|
          id = (10_000 + i).to_i64
          index.add(id, vectors[i])
          index.delete(id) if i.even?
          Fiber.yield
        end
        mixed_done.send(nil)
      end
      5.times { mixed_done.receive }
      index.size.should eq(625)
    {% end %}
  end
end
