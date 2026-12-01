#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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
    std::vector<T> value(count);
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(value.data()), count * sizeof(T)))
        throw std::runtime_error("Cannot read: " + path);
    return value;
}

FloatRowMat load_matrix(const std::string& path, size_t rows, size_t cols) {
    auto bytes = load<float>(path, rows * cols);
    FloatRowMat matrix(rows, cols);
    std::memcpy(matrix.data(), bytes.data(), bytes.size() * sizeof(float));
    return matrix;
}

size_t align64(size_t bytes) { return ((bytes + 63) / 64) * 64; }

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

    uint32_t row_id(const uint8_t* record) const {
        return uint32_t(record[0]) | (uint32_t(record[1]) << 8) |
               (uint32_t(record[2]) << 16) | (uint32_t(record[3]) << 24);
    }

    void decode(const uint8_t* record, uint8_t* native) const {
        std::memset(native, 0, native_bytes);
        size_t position = 4;
        std::memcpy(native, record + position, 8 * segments);
        position += 8 * segments;
        std::memcpy(native + short_offset, record + position, short_bytes);
        position += short_bytes;
        std::memcpy(native + long_offset, record + position, long_bytes);
        position += long_bytes;
        std::memcpy(native + factors_offset, record + position, 8 * segments);
    }
};

int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr << "PREPARED N NQ POLICY CODEC_PREFIX PROBES_U32 P OUTPUT_PREFIX\n";
        return 2;
    }
    const std::string prepared = argv[1], policy = argv[4], prefix = argv[5];
    const size_t n = std::stoull(argv[2]), nq = std::stoull(argv[3]), p = std::stoull(argv[7]);
    const std::string output = argv[8];
    if ((nq == 0 || nq > 400) || p == 0 || p > 512 || n > UINT32_MAX || std::filesystem::exists(output + ".candidates.tsv") || std::filesystem::exists(output + ".search.json"))
        throw std::runtime_error("Invalid bounded replay or existing output");
    omp_set_num_threads(4);
    Eigen::setNbThreads(1);
    SaqData parameters;
    {
        std::ifstream stream(prefix + ".parameters.bin", std::ios::binary);
        parameters.load(stream);
    }
    WireLayout layout(parameters);
    SaqSingleDataWrapper check_layout(parameters.quant_plan);
    if (check_layout.total_memory_size() != layout.native_bytes)
        throw std::runtime_error("Independent layout does not match native size");
    auto records = load<uint8_t>(prefix + ".packed.bin", n * layout.wire_bytes);
    auto assignment = load<uint32_t>(prepared + "/assignment_" + policy + ".u32", n);
    auto probes = load<uint32_t>(argv[6], nq * 512);
    auto queries = load_matrix(prepared + "/queries_pca.f32", nq, 768);
    auto centroids = load_matrix(prepared + "/centroids_pca.f32", 4096, 768);
    std::vector<std::vector<uint32_t>> cells(4096);
    for (size_t row = 0; row < n; ++row) {
        if (layout.row_id(records.data() + row * layout.wire_bytes) != row || assignment[row] >= 4096)
            throw std::runtime_error("Invalid wire ID or assignment");
        cells[assignment[row]].push_back(uint32_t(row));
    }
    const size_t capacity = (3 * n + 8191) / 8192;
    if (policy == "strict_cap1.5")
        for (const auto& cell : cells)
            if (cell.size() > capacity) throw std::runtime_error("Capacity violation");

    std::vector<size_t> pool_sizes(nq), nonfinite(nq);
    std::vector<std::vector<Hit>> results(nq);
    std::vector<float> boundary_gap(nq);
    std::vector<size_t> boundary_ties(nq);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t qi = 0; qi < nq; ++qi) {
        // A max heap retains 257 minima. Its independent selection path also exposes the first excluded hit.
        std::priority_queue<Hit> best;
        SaqSingleDataWrapper wrapper(parameters.quant_plan);
        alignas(64) uint8_t native[4096];
        wrapper.set_memory_base(native);
        SearcherConfig config;
        config.dist_type = DistType::L2Sqr;
        bool used[4096] = {};
        for (size_t j = 0; j < p; ++j) {
            const auto cluster = probes[qi * 512 + j];
            if (cluster >= 4096 || used[cluster]) {
                ++nonfinite[qi];
                continue;
            }
            used[cluster] = true;
            FloatVec residual = queries.row(qi) - centroids.row(cluster);
            SaqSingleEstimator<DistType::L2Sqr> estimator(parameters, config, residual);
            for (uint32_t row : cells[cluster]) {
                layout.decode(records.data() + size_t(row) * layout.wire_bytes, native);
                const float distance = estimator.compAccurateDist(wrapper);
                ++pool_sizes[qi];
                if (!std::isfinite(distance)) {
                    ++nonfinite[qi];
                    continue;
                }
                const Hit hit(distance, row);
                if (best.size() < 257) best.push(hit);
                else if (hit < best.top()) {
                    best.pop();
                    best.push(hit);
                }
            }
        }
        std::vector<Hit> selected;
        while (!best.empty()) {
            selected.push_back(best.top());
            best.pop();
        }
        std::reverse(selected.begin(), selected.end());
        if (selected.size() == 257) {
            boundary_gap[qi] = selected[256].first - selected[255].first;
            boundary_ties[qi] = selected[256].first == selected[255].first;
            selected.resize(256);
        }
        results[qi] = std::move(selected);
    }


    size_t failures = 0, total_pool = 0, retained = 0;
    for (size_t qi = 0; qi < nq; ++qi) {
        failures += nonfinite[qi];
        total_pool += pool_sizes[qi];
        retained += results[qi].size();
    }
    if (failures) throw std::runtime_error("Nonfinite estimates or invalid probes");
    std::ofstream tsv(output + ".candidates.tsv");
    tsv << "query_row\tdocument_row\tcosine_estimate\n" << std::setprecision(9);
    for (size_t qi = 0; qi < nq; ++qi)
        for (auto [distance, row] : results[qi])
            tsv << qi << '\t' << row << '\t' << (1.0f - 0.5f * distance) << '\n';
    if (!tsv) throw std::runtime_error("Candidate write failed");
    std::ofstream stream(output + ".search.json");
    stream << std::setprecision(9) << "{\"status\":\"complete\",\"N\":" << n
           << ",\"NQ\":" << nq << ",\"p\":" << p << ",\"probe_stride\":512"
           << ",\"policy\":\"" << policy << "\",\"wire_bytes\":" << layout.wire_bytes
           << ",\"all_wire_IDs_checked\":" << n << ",\"capacity_formula\":" << capacity
           << ",\"total_scored_pool_records\":" << total_pool << ",\"retained_positions\":" << retained
           << ",\"failure_count\":0,\"queries\":[";
    for (size_t qi = 0; qi < nq; ++qi) {
        if (qi) stream << ',';
        stream << "{\"query_row\":" << qi << ",\"pool_size\":" << pool_sizes[qi]
               << ",\"retained\":" << results[qi].size()
               << ",\"boundary_distance_gap\":" << boundary_gap[qi]
               << ",\"boundary_distance_tie\":" << boundary_ties[qi] << '}';
    }
    stream << "]}\n";
    if (!stream) throw std::runtime_error("Search metadata write failed");
    return 0;
}
