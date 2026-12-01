#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

#include "defines.hpp"
#include "quantization/saq_data.hpp"
#include "quantization/saq_estimator.hpp"
#include "quantization/saq_quantizer.hpp"
#include "quantization/single_data.hpp"

using namespace saqlib;

FloatRowMat matrix(const std::string& path, size_t rows, size_t cols) {
    FloatRowMat result(rows, cols);
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(result.data()), rows * cols * sizeof(float)))
        throw std::runtime_error("Short matrix: " + path);
    return result;
}

template<class T> std::vector<T> read(const std::string& path, size_t count) {
    std::vector<T> result(count);
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(result.data()), count * sizeof(T)))
        throw std::runtime_error("Short array: " + path);
    return result;
}

struct Section { size_t offset, bytes; };

struct Layout {
    std::vector<Section> sections;
    size_t native_bytes, packed_bytes = 4;

    explicit Layout(const std::vector<std::pair<size_t, size_t>>& plan) {
        static_assert(sizeof(float) == 4 && sizeof(ExFactor) == 8 && sizeof(uint32_t) == 4);
        static_assert(std::endian::native == std::endian::little);
        alignas(64) uint8_t buffer[4096] = {};
        SaqSingleDataWrapper wrapper(plan);
        native_bytes = wrapper.total_memory_size();
        if (native_bytes > sizeof(buffer) || plan.empty()) throw std::runtime_error("Unsupported native layout");
        wrapper.set_memory_base(buffer);
        auto offset = [&](const void* pointer) { return static_cast<const uint8_t*>(pointer) - buffer; };
        size_t short_offset = 0, long_offset = 0, short_bytes = 0, long_bytes = 0;
        for (size_t i = 0; i < plan.size(); ++i) {
            auto [dimension, bits] = plan[i];
            if (bits > 0) {
                if (!short_bytes) short_offset = offset(wrapper.get_segment(i).short_code());
                short_bytes += dimension / 8;
            }
            if (bits > 1) {
                if (!long_bytes) long_offset = offset(wrapper.get_segment(i).long_code());
                long_bytes += dimension * (bits - 1) / 8;
            }
        }
        sections = {{size_t(offset(&wrapper.get_segment(0).factor_o_l2norm())), plan.size() * 8},
                    {short_offset, short_bytes}, {long_offset, long_bytes},
                    {size_t(offset(&wrapper.get_segment(0).long_factor())), plan.size() * sizeof(ExFactor)}};
        for (const auto& section : sections) packed_bytes += section.bytes;
    }

    void pack(const uint8_t* native, uint32_t row, uint8_t* packed) const {
        // The wire ID is explicitly little-endian, independent of host byte order.
        for (size_t j = 0; j < 4; ++j) packed[j] = uint8_t(row >> (8 * j));
        size_t position = 4;
        for (const auto& section : sections) {
            std::memcpy(packed + position, native + section.offset, section.bytes);
            position += section.bytes;
        }
    }

    uint32_t unpack(const uint8_t* packed, uint8_t* native) const {
        std::memset(native, 0, native_bytes);
        size_t position = 4;
        for (const auto& section : sections) {
            std::memcpy(native + section.offset, packed + position, section.bytes);
            position += section.bytes;
        }
        uint32_t row = 0;
        for (size_t j = 0; j < 4; ++j) row |= uint32_t(packed[j]) << (8 * j);
        return row;
    }
};

void encode(const std::string& input, size_t n, size_t d, size_t l,
            const std::string& policy, float bits, const std::string& prefix) {
    auto vectors = matrix(input + "/vectors_pca.f32", n, d);
    auto centroids = matrix(input + "/centroids_pca.f32", l, d);
    auto variance = matrix(input + "/variance.f32", 1, d);
    auto assignment = read<uint32_t>(input + "/assignment_" + policy + ".u32", n);
    QuantizeConfig config;
    config.avg_bits = bits;
    config.enable_segmentation = true;
    config.single.use_fastscan = false;
    SaqDataMaker maker(config, d);
    maker.set_variance(variance.row(0));
    auto parameters = maker.return_data();
    Layout layout(parameters->quant_plan);
    std::vector<uint8_t> packed(n * layout.packed_bytes);
    size_t mismatches = 0, nonfinite_factors = 0;
    std::atomic<size_t> processed{0};
    #pragma omp parallel reduction(+:mismatches,nonfinite_factors)
    {
        SAQuantizerSingle quantizer(parameters.get());
        SaqSingleDataWrapper wrapper(parameters->quant_plan);
        alignas(64) uint8_t native[4096], restored[4096];
        wrapper.set_memory_base(native);
        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            std::memset(native, 0, layout.native_bytes);
            FloatVec residual = vectors.row(i) - centroids.row(assignment[i]);
            quantizer.quantize(residual, &wrapper);
            layout.pack(native, uint32_t(i), packed.data() + i * layout.packed_bytes);
            auto row = layout.unpack(packed.data() + i * layout.packed_bytes, restored);
            mismatches += row != i || std::memcmp(native, restored, layout.native_bytes) != 0;
            for (size_t j = 0; j < parameters->quant_plan.size(); ++j) {
                const float* factor = reinterpret_cast<const float*>(&wrapper.get_segment(j).long_factor());
                nonfinite_factors += !std::isfinite(factor[0]);
                nonfinite_factors += !std::isfinite(factor[1]);
            }
            auto completed = processed.fetch_add(1, std::memory_order_relaxed) + 1;
            if (completed % 100000 == 0) {
                #pragma omp critical
                { std::cerr << "encoded " << completed << '/' << n << '\n'; }
            }
        }
    }
    if (mismatches) throw std::runtime_error("Packed/native equality failed");
    {
        std::ofstream file(prefix + ".parameters.bin", std::ios::binary);
        parameters->save(file);
    }
    {
        std::ofstream file(prefix + ".packed.bin", std::ios::binary);
        if (!file.write(reinterpret_cast<char*>(packed.data()), packed.size())) throw std::runtime_error("Write failed");
    }
    // Reopen the serialized file and compare every byte before a separate search process reads it.
    {
        std::ifstream file(prefix + ".packed.bin", std::ios::binary);
        std::vector<uint8_t> block(1 << 20);
        for (size_t start = 0; start < packed.size(); start += block.size()) {
            auto count = std::min(block.size(), packed.size() - start);
            if (!file.read(reinterpret_cast<char*>(block.data()), count) ||
                !std::equal(block.begin(), block.begin() + count, packed.begin() + start))
                throw std::runtime_error("Serialized packed-file equality failed");
        }
    }
    SaqData reloaded;
    {
        std::ifstream file(prefix + ".parameters.bin", std::ios::binary);
        reloaded.load(file);
    }
    if (reloaded.quant_plan != parameters->quant_plan) throw std::runtime_error("Parameter plan changed after reload");
    auto query = matrix(input + "/queries_pca.f32", 1, d);
    SAQuantizerSingle check_quantizer(parameters.get());
    SaqSingleDataWrapper before(parameters->quant_plan), after(reloaded.quant_plan);
    SearcherConfig search_config;
    search_config.dist_type = DistType::L2Sqr;
    float estimator_error = 0;
    for (size_t i = 0; i < std::min<size_t>(32, n); ++i) {
        alignas(64) uint8_t native[4096] = {}, restored[4096] = {};
        before.set_memory_base(native);
        after.set_memory_base(restored);
        FloatVec residual = vectors.row(i) - centroids.row(assignment[i]);
        check_quantizer.quantize(residual, &before);
        layout.unpack(packed.data() + i * layout.packed_bytes, restored);
        FloatVec query_residual = query.row(0) - centroids.row(assignment[i]);
        SaqSingleEstimator<DistType::L2Sqr> a(*parameters, search_config, query_residual);
        SaqSingleEstimator<DistType::L2Sqr> b(reloaded, search_config, query_residual);
        float da = a.compAccurateDist(before), db = b.compAccurateDist(after);
        if (!std::isfinite(da) || !std::isfinite(db)) throw std::runtime_error("Nonfinite reload gate score");
        estimator_error = std::max(estimator_error, std::abs(da - db));
    }
    if (estimator_error > 1e-5) throw std::runtime_error("Reloaded estimator gate failed");
    std::ofstream meta(prefix + ".codec.json");
    meta << "{\"official_saq_commit\":\"2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52\","
         << "\"implementation\":\"official_source_plus_onebit_code_transfer_fix\","
         << "\"N\":" << n << ",\"D\":" << d << ",\"L\":" << l
         << ",\"average_bits_requested\":" << bits << ",\"native_record_bytes\":" << layout.native_bytes
         << ",\"packed_record_bytes_with_ID\":" << layout.packed_bytes << ",\"document_ID_bytes\":4,"
         << "\"packed_roundtrip_mismatches\":" << mismatches << ",\"serialized_all_bytes_equal\":true,"
         << "\"reloaded_estimator_samples\":" << std::min<size_t>(32, n) << ",\"reloaded_estimator_max_error\":" << estimator_error << ','
         << "\"nonfinite_long_factor_fields\":" << nonfinite_factors << ",\"pruning_used\":false,\"plan\":[";
    for (size_t i = 0; i < parameters->quant_plan.size(); ++i) {
        if (i) meta << ',';
        meta << '[' << parameters->quant_plan[i].first << ',' << parameters->quant_plan[i].second << ']';
    }
    meta << "],\"sections\":[";
    for (size_t i = 0; i < layout.sections.size(); ++i) {
        if (i) meta << ',';
        meta << "{\"offset\":" << layout.sections[i].offset << ",\"bytes\":" << layout.sections[i].bytes << '}';
    }
    meta << "]}\n";
}

void search(const std::string& input, size_t n, size_t d, size_t l, size_t nq,
            const std::string& policy, const std::string& prefix, size_t probes, const std::string& output) {
    SaqData parameters;
    {
        std::ifstream file(prefix + ".parameters.bin", std::ios::binary);
        parameters.load(file);
    }
    Layout layout(parameters.quant_plan);
    auto packed = read<uint8_t>(prefix + ".packed.bin", n * layout.packed_bytes);
    auto centroids = matrix(input + "/centroids_pca.f32", l, d);
    auto queries = matrix(input + "/queries_pca.f32", nq, d);
    auto assignment = read<uint32_t>(input + "/assignment_" + policy + ".u32", n);
    auto probe_ids = read<uint32_t>(input + "/probes.u32", nq * 128);
    std::vector<std::vector<uint32_t>> members(l);
    for (size_t i = 0; i < n; ++i) {
        if (assignment[i] >= l) throw std::runtime_error("Invalid assignment");
        members[assignment[i]].push_back(uint32_t(i));
    }
    std::vector<std::vector<std::pair<float, uint32_t>>> results(nq);
    size_t bad_scores = 0, bad_ids = 0;
    std::atomic<size_t> queried{0};
    #pragma omp parallel reduction(+:bad_scores,bad_ids)
    {
        SaqSingleDataWrapper wrapper(parameters.quant_plan);
        alignas(64) uint8_t native[4096];
        wrapper.set_memory_base(native);
        SearcherConfig config;
        config.dist_type = DistType::L2Sqr;
        #pragma omp for schedule(dynamic,1)
        for (size_t qi = 0; qi < nq; ++qi) {
            std::vector<std::pair<float, uint32_t>> scored;
            for (size_t pi = 0; pi < probes; ++pi) {
                auto cluster = probe_ids[qi * 128 + pi];
                FloatVec residual = queries.row(qi) - centroids.row(cluster);
                SaqSingleEstimator<DistType::L2Sqr> estimator(parameters, config, residual);
                for (auto row : members[cluster]) {
                    auto decoded_id = layout.unpack(packed.data() + size_t(row) * layout.packed_bytes, native);
                    bad_ids += decoded_id != row;
                    float distance = estimator.compAccurateDist(wrapper);
                    bad_scores += !std::isfinite(distance);
                    scored.emplace_back(distance, row);
                }
            }
            auto k = std::min<size_t>(256, scored.size());
            std::partial_sort(scored.begin(), scored.begin() + k, scored.end());
            scored.resize(k);
            results[qi] = std::move(scored);
            auto completed = queried.fetch_add(1, std::memory_order_relaxed) + 1;
            if (completed % 25 == 0) {
                #pragma omp critical
                { std::cerr << "queried " << completed << '/' << nq << " p=" << probes << '\n'; }
            }
        }
    }
    if (bad_ids || bad_scores) throw std::runtime_error("Invalid packed ID or nonfinite SAQ estimate");
    std::ofstream stream(output + ".candidates.tsv");
    stream << "query_row\tdocument_row\tcosine_estimate\n" << std::setprecision(9);
    for (size_t qi = 0; qi < nq; ++qi)
        for (auto [distance, row] : results[qi]) stream << qi << '\t' << row << '\t' << (1.0f - 0.5f * distance) << '\n';
    std::ofstream meta(output + ".search.json");
    meta << "{\"N\":" << n << ",\"NQ\":" << nq << ",\"p\":" << probes
         << ",\"reopened_packed_records\":true,\"reopened_parameters\":true,\"bad_ids\":" << bad_ids
         << ",\"nonfinite_scores\":" << bad_scores << ",\"score\":\"1 - squared_L2_estimate/2; unit original vectors\"}\n";
}

int main(int argc, char** argv) {
    unsigned courier_seed = 20260915;
    if (const char* text = std::getenv("COURIER_SAQ_SEED")) courier_seed = static_cast<unsigned>(std::stoul(text));
    std::cerr << "saq_srand_seed " << courier_seed << '\n';
    std::srand(courier_seed);
    omp_set_num_threads(4);
    Eigen::setNbThreads(1);
    if (argc == 9 && std::string(argv[1]) == "encode") {
        encode(argv[2], std::stoull(argv[3]), std::stoull(argv[4]), std::stoull(argv[5]), argv[6], std::stof(argv[7]), argv[8]);
    } else if (argc == 11 && std::string(argv[1]) == "search") {
        search(argv[2], std::stoull(argv[3]), std::stoull(argv[4]), std::stoull(argv[5]), std::stoull(argv[6]),
               argv[7], argv[8], std::stoull(argv[9]), argv[10]);
    } else {
        std::cerr << "encode INPUT N D L POLICY B PREFIX | search INPUT N D L NQ POLICY PREFIX P OUTPUT\n";
        return 2;
    }
}
