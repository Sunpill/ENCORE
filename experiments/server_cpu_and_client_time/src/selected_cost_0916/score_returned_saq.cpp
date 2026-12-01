#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>
#include "defines.hpp"
#include "quantization/saq_data.hpp"
#include "quantization/saq_estimator.hpp"
#include "quantization/single_data.hpp"

using namespace saqlib;
using Hit = std::pair<float, uint32_t>;

template<class T> std::vector<T> load(const std::string& path, size_t count) {
    if (std::filesystem::file_size(path) != count * sizeof(T))
        throw std::runtime_error("Unexpected file size: " + path);
    std::vector<T> values(count);
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(values.data()), count * sizeof(T)))
        throw std::runtime_error("Cannot read: " + path);
    return values;
}

uint32_t u32(const uint8_t* value) {
    return uint32_t(value[0]) | (uint32_t(value[1]) << 8) |
           (uint32_t(value[2]) << 16) | (uint32_t(value[3]) << 24);
}

size_t align64(size_t bytes) { return (bytes + 63) / 64 * 64; }

// Arithmetic wire layout independently checked by the earlier full-query replay.
struct WireLayout {
    size_t segments, short_bytes = 0, long_bytes = 0;
    size_t short_offset, long_offset, factors_offset, native_bytes, wire_bytes;
    explicit WireLayout(const SaqData& parameters) : segments(parameters.quant_plan.size()) {
        size_t dimensions = 0;
        for (auto [dimension, bits] : parameters.quant_plan) {
            if (dimension % 64 || bits > KMaxQuantizeBits) throw std::runtime_error("Unsupported plan");
            dimensions += dimension;
            if (bits) short_bytes += dimension / 8;
            if (bits > 1) long_bytes += dimension * (bits - 1) / 8;
        }
        if (dimensions != 768 || !segments) throw std::runtime_error("Unexpected dimensions");
        short_offset = align64(8 * segments);
        long_offset = short_offset + align64(short_bytes);
        factors_offset = long_offset + long_bytes;
        native_bytes = factors_offset + 8 * segments;
        wire_bytes = 4 + 16 * segments + short_bytes + long_bytes;
        if (native_bytes > 4096) throw std::runtime_error("Native buffer exceeded");
    }
    void decode(const uint8_t* record, uint8_t* native) const {
        std::memset(native, 0, native_bytes);
        size_t position = 4;
        std::memcpy(native, record + position, 8 * segments); position += 8 * segments;
        std::memcpy(native + short_offset, record + position, short_bytes); position += short_bytes;
        std::memcpy(native + long_offset, record + position, long_bytes); position += long_bytes;
        std::memcpy(native + factors_offset, record + position, 8 * segments);
    }
};

int main(int argc, char** argv) {
    if (argc != 11) {
        std::cerr << "PARAMETERS CENTROIDS QUERY RETURNED_CLUSTERS REQUESTED_CELLS CAPACITY WIRE_BYTES N R OUTPUT_JSON\n";
        return 2;
    }
    const size_t capacity = std::stoull(argv[6]), expected_wire = std::stoull(argv[7]);
    const size_t n = std::stoull(argv[8]), wanted = std::stoull(argv[9]);
    if (!capacity || !wanted || wanted > n || n > UINT32_MAX || std::filesystem::exists(argv[10]))
        throw std::runtime_error("Invalid geometry or existing output");
    omp_set_num_threads(1); Eigen::setNbThreads(1);
    const auto start = std::chrono::steady_clock::now();
    SaqData parameters;
    { std::ifstream stream(argv[1], std::ios::binary); parameters.load(stream); }
    WireLayout layout(parameters);
    SaqSingleDataWrapper wrapper(parameters.quant_plan);
    if (layout.wire_bytes != expected_wire || wrapper.total_memory_size() != layout.native_bytes)
        throw std::runtime_error("Wire/native layout mismatch");
    auto centers = load<float>(argv[2], 4096 * 768);
    auto query = load<float>(argv[3], 768);
    const size_t selected_count = std::filesystem::file_size(argv[5]) / 4;
    if (selected_count == 0 || selected_count > 4096) throw std::runtime_error("Invalid selected cell count");
    auto cells = load<uint32_t>(argv[5], selected_count);
    const size_t record_bytes = 4 + capacity * expected_wire;
    auto returned = load<uint8_t>(argv[4], selected_count * record_bytes);
    bool selected[4096] = {};
    std::unordered_set<uint32_t> seen;
    std::priority_queue<Hit> heap;
    alignas(64) uint8_t native[4096];
    wrapper.set_memory_base(native);
    SearcherConfig config; config.dist_type = DistType::L2Sqr;
    size_t pool = 0;
    for (size_t c = 0; c < cells.size(); ++c) {
        const auto cell = cells[c];
        if (cell >= 4096 || selected[cell]) throw std::runtime_error("Invalid or duplicate cell");
        selected[cell] = true;
        const uint8_t* block = returned.data() + c * record_bytes;
        const size_t length = u32(block);
        if (length > capacity) throw std::runtime_error("Invalid returned length");
        FloatVec residual(768);
        for (size_t d = 0; d < 768; ++d) residual[d] = query[d] - centers[cell * 768 + d];
        SaqSingleEstimator<DistType::L2Sqr> estimator(parameters, config, residual);
        for (size_t j = 0; j < length; ++j) {
            const auto* record = block + 4 + j * expected_wire;
            const uint32_t row = u32(record);
            if (row >= n || !seen.insert(row).second) throw std::runtime_error("Invalid or duplicate document");
            layout.decode(record, native);
            const float distance = estimator.compAccurateDist(wrapper);
            if (!std::isfinite(distance)) throw std::runtime_error("Nonfinite estimate");
            const Hit hit(distance, row);
            if (heap.size() < wanted) heap.push(hit);
            else if (hit < heap.top()) { heap.pop(); heap.push(hit); }
            ++pool;
        }
        for (size_t j = 4 + length * expected_wire; j < record_bytes; ++j)
            if (block[j] != 0) throw std::runtime_error("Nonzero cluster padding");
    }
    std::vector<Hit> rank;
    while (!heap.empty()) { rank.push_back(heap.top()); heap.pop(); }
    std::reverse(rank.begin(), rank.end());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::ofstream output(argv[10]);
    output << std::setprecision(9) << "{\"status\":\"PASS\",\"pool_size\":" << pool
           << ",\"score_and_load_s\":" << seconds << ",\"candidate_ids\":[";
    for (size_t i = 0; i < rank.size(); ++i) { if (i) output << ','; output << rank[i].second; }
    output << "],\"cosine_estimates\":[";
    for (size_t i = 0; i < rank.size(); ++i) { if (i) output << ','; output << 1.0f - 0.5f * rank[i].first; }
    output << "],\"scope\":\"Official SAQ estimator applied only to returned packed records with public parameters, centroids and one cached query. No original corpus codes or candidate cache read.\"}\n";
}
