#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "defines.hpp"
#include "quantization/saq_data.hpp"
#include "quantization/saq_estimator.hpp"
#include "quantization/saq_quantizer.hpp"
#include "quantization/single_data.hpp"
#include "utils/memory.hpp"

using namespace saqlib;

FloatRowMat read_matrix(const std::string& path, size_t rows, size_t cols) {
    FloatRowMat value(rows, cols);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(value.data()), rows * cols * sizeof(float))) {
        throw std::runtime_error("Short float32 matrix: " + path);
    }
    return value;
}

std::vector<uint32_t> read_ids(const std::string& path, size_t count) {
    std::vector<uint32_t> value(count);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(value.data()), count * sizeof(uint32_t))) {
        throw std::runtime_error("Short uint32 vector: " + path);
    }
    return value;
}

int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr << "saq_probe INPUT_DIR N D L NQ P B OUTPUT_PREFIX\n";
        return 2;
    }
    std::srand(20260915);
    const std::string input = argv[1];
    const size_t n = std::stoull(argv[2]), d = std::stoull(argv[3]);
    const size_t l = std::stoull(argv[4]), nq = std::stoull(argv[5]);
    const size_t probes = std::stoull(argv[6]);
    const float bits = std::stof(argv[7]);
    const std::string output = argv[8];
    auto vectors = read_matrix(input + "/vectors_pca.f32", n, d);
    auto centroids = read_matrix(input + "/centroids_pca.f32", l, d);
    auto queries = read_matrix(input + "/queries_pca.f32", nq, d);
    auto variance = read_matrix(input + "/variance.f32", 1, d);
    auto assignment = read_ids(input + "/assignment.u32", n);
    auto probe_ids = read_ids(input + "/probes.u32", nq * probes);

    QuantizeConfig cfg;
    cfg.avg_bits = bits;
    cfg.enable_segmentation = true;
    cfg.single.use_fastscan = false;
    SaqDataMaker maker(cfg, d);
    maker.set_variance(variance.row(0));
    auto parameters = maker.return_data();
    for (const auto& part : parameters->quant_plan) std::cerr << "plan " << part.first << " " << part.second << "\n";
    SAQuantizerSingle quantizer(parameters.get());
    const size_t record_bytes = SaqSingleDataWrapper::calculate_memory_size(parameters->quant_plan);
    const size_t stride = ((record_bytes + 63) / 64) * 64;
    auto storage = memory::make_unique_array<uint8_t>(stride * n, 64);
    std::fill_n(storage.get(), stride * n, uint8_t{0});
    std::vector<std::vector<uint32_t>> members(l);
    SaqSingleDataWrapper wrapper(parameters->quant_plan);
    for (size_t i = 0; i < n; ++i) {
        if (assignment[i] >= l) throw std::runtime_error("Invalid cluster id");
        members[assignment[i]].push_back(i);
        FloatVec residual = vectors.row(i) - centroids.row(assignment[i]);
        wrapper.set_memory_base(storage.get() + stride * i);
        quantizer.quantize(residual, &wrapper);
        if (i % 100000 == 0) std::cerr << "quantized " << i << "/" << n << "\n";
    }
    {
        std::ofstream file(output + ".parameters.bin", std::ios::binary);
        parameters->save(file);
    }
    {
        std::ofstream file(output + ".records.bin", std::ios::binary);
        for (size_t i = 0; i < n; ++i)
            file.write(reinterpret_cast<char*>(storage.get() + stride * i), record_bytes);
    }
    SaqData reloaded;
    {
        std::ifstream file(output + ".parameters.bin", std::ios::binary);
        reloaded.load(file);
        if (reloaded.quant_plan != parameters->quant_plan) throw std::runtime_error("Parameter roundtrip mismatch");
    }
    std::fill_n(storage.get(), stride * n, uint8_t{0});
    {
        std::ifstream file(output + ".records.bin", std::ios::binary);
        for (size_t i = 0; i < n; ++i)
            if (!file.read(reinterpret_cast<char*>(storage.get() + stride * i), record_bytes))
                throw std::runtime_error("Record roundtrip short read");
    }
    SearcherConfig search;
    search.dist_type = DistType::L2Sqr;
    std::ofstream run(output + ".candidates.tsv");
    run << std::setprecision(9);
    run << "query_row\tdocument_row\tscore\n";
    for (size_t qi = 0; qi < nq; ++qi) {
        std::vector<std::pair<float, uint32_t>> scored;
        for (size_t pi = 0; pi < probes; ++pi) {
            const size_t cluster = probe_ids[qi * probes + pi];
            if (cluster >= l) throw std::runtime_error("Invalid probe cluster");
            FloatVec query = queries.row(qi) - centroids.row(cluster);
            SaqSingleEstimator<DistType::L2Sqr> estimator(reloaded, search, query);
            for (auto id : members[cluster]) {
                wrapper.set_memory_base(storage.get() + stride * id);
                float distance = estimator.compAccurateDist(wrapper);
                if (!std::isfinite(distance)) throw std::runtime_error("Nonfinite SAQ score");
                scored.emplace_back(distance, id);
            }
        }
        const size_t k = std::min<size_t>(256, scored.size());
        std::partial_sort(scored.begin(), scored.begin() + k, scored.end());
        for (size_t i = 0; i < k; ++i)
            run << qi << '\t' << scored[i].second << '\t' << -scored[i].first << '\n';
        if (qi % 25 == 0) std::cerr << "queried " << qi << "/" << nq << "\n";
    }
    std::ofstream manifest(output + ".codec.json");
    manifest << "{\"official_saq_commit\":\"2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52\","
             << "\"implementation_variant\":\"official_source_plus_onebit_code_transfer_fix\",\"N\":" << n << ",\"D\":" << d << ",\"L\":" << l
             << ",\"NQ\":" << nq << ",\"p\":" << probes << ",\"average_bits_requested\":" << bits
             << ",\"library_record_bytes_including_factors_alignment\":" << record_bytes
             << ",\"in_memory_stride_bytes\":" << stride << ",\"document_id_bytes_extra\":4,\"plan\":[";
    for (size_t i = 0; i < parameters->quant_plan.size(); ++i) {
        if (i) manifest << ',';
        manifest << '[' << parameters->quant_plan[i].first << ',' << parameters->quant_plan[i].second << ']';
    }
    manifest << "]}\n";
}
