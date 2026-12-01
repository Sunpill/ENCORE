#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include "quantization/saq_data.hpp"
#include "quantization/quantizer.hpp"
#include "quantization/caq/caq_estimator.hpp"

using namespace saqlib;

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const size_t bits = std::stoull(argv[1]), dim = 320;
    BaseQuantizerData data;
    data.num_dim_pad = dim;
    data.num_bits = bits;
    data.cfg.random_rotation = false;
    data.cfg.use_fastscan = false;
    QuantizerSingle quantizer(&data);
    SaqSingleDataWrapper wrapper({{dim, bits}});
    const auto bytes = wrapper.total_memory_size();
    auto memory = memory::make_unique_array<uint8_t>(((bytes + 63) / 64) * 64, 64);
    wrapper.set_memory_base(memory.get());
    SearcherConfig search;
    search.dist_type = DistType::L2Sqr;
    std::ofstream output(argv[2], std::ios::binary);
    double largest_error = 0;
    size_t nonfinite_error_factors = 0;
    for (size_t row = 0; row < 33; ++row) {
        FloatVec x(dim), q(dim);
        for (size_t j = 0; j < dim; ++j) {
            x[j] = row == 32 ? 0.0f : std::sin((row + 1) * (j + 1) * 0.071);
            q[j] = std::cos((row + 2) * (j + 1) * 0.037);
        }
        CAQEncoder encoder(dim, bits, data.cfg);
        QuantBaseCode base;
        encoder.encode_and_fac(x, base, nullptr);
        if (bits && base.code.size() != dim) {
            std::cout << "{\"bits\":" << bits << ",\"code_size\":" << base.code.size()
                      << ",\"required\":" << dim << ",\"gate\":\"missing_code\"}\n";
            return 3;
        }
        std::fill_n(memory.get(), bytes, uint8_t{0});
        quantizer.quantize(x, &wrapper.get_segment(0));
        CaqSingleEstimator<DistType::L2Sqr> estimator(data, search, q);
        const float actual = estimator.compAccurateDist(wrapper.get_segment(0));
        double expected = x.squaredNorm() + q.squaredNorm();
        if (bits) {
            CaqCode raw;
            encoder.encode(x, raw);
            const double scale = raw.ip_o_oa ? x.squaredNorm() / raw.ip_o_oa : 0;
            double inner = 0;
            for (size_t j = 0; j < dim; ++j)
                inner += q[j] * ((raw.code[j] + 0.5) * raw.delta + raw.v_mi);
            expected -= 2 * scale * inner;
            nonfinite_error_factors += !std::isfinite(wrapper.get_segment(0).long_factor().error);
        }
        const double error = std::abs(actual - expected);
        if (!std::isfinite(actual) || error > 0.0002) throw std::runtime_error("Packed distance differs from scalar formula");
        largest_error = std::max(largest_error, error);
        output.write(reinterpret_cast<char*>(memory.get()), bytes);
    }
    std::cout << "{\"bits\":" << bits << ",\"rows\":33,\"max_abs_distance_error\":"
              << largest_error << ",\"unused_nonfinite_error_factors\":" << nonfinite_error_factors
              << ",\"gate\":\"passed\"}\n";
}
