require "vector-distance"
require "./hnsw/index"

module Hnsw
  VERSION = "0.1.0"

  alias Error = VectorDistance::Error
  alias Metric = VectorDistance::Metric
  alias HnswIndex = Index
end
