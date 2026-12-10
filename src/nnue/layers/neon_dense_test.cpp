#include "layer.h"
#include "relu.h"
#include "../accumulator/accumulator.h"
#include <memory>
#include <iterator>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#if !defined(__aarch64__) && !defined(__ARM_NEON)
#error "This test must be compiled for an ARM NEON target"
#endif

int main() {
    constexpr int N = 1536;
    Layer::Linear<int8_t, N, 1> layer;
    alignas(64) uint8_t input[N];
    int32_t output[4] = {0, 0, 0, 0};
    layer.scaleA = 255.0f;
    layer.scaleC = 1.0f;
    layer.biases[0] = 0;

    uint32_t state = 0x6D2B79F5u;
    auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };

    for (int sample = 0; sample < 512; ++sample) {
        for (int i = 0; i < N; ++i) {
            input[i] = static_cast<uint8_t>(next() & 0xffu);
            layer.weights[i] = static_cast<int8_t>(static_cast<int>(next() % 255u) - 127);
        }
        // Include explicit edge pairs that exercise positive and negative saturation.
        if (sample == 0) {
            for (int i = 0; i < N; i += 2) {
                input[i] = input[i + 1] = 255;
                layer.weights[i] = layer.weights[i + 1] = 127;
            }
        } else if (sample == 1) {
            for (int i = 0; i < N; i += 2) {
                input[i] = input[i + 1] = 255;
                layer.weights[i] = layer.weights[i + 1] = -128;
            }
        }

        int64_t expected = 0;
        for (int i = 0; i < N; i += 2) {
            const int pair = static_cast<int>(input[i]) * static_cast<int>(layer.weights[i])
                           + static_cast<int>(input[i + 1]) * static_cast<int>(layer.weights[i + 1]);
            expected += std::clamp(pair, -32768, 32767);
        }

        output[0] = output[1] = output[2] = output[3] = 0;
        layer.execute(input, output);
        if (output[0] != expected) {
            std::fprintf(stderr, "NEON dense mismatch sample=%d expected=%lld actual=%d\n",
                         sample, static_cast<long long>(expected), output[0]);
            return 1;
        }
    }

    // Verify the vectorized clamp/pack ReLU against the scalar definition.
    alignas(64) int32_t reluInput[1536];
    alignas(64) uint8_t reluOutput[1536];
    CRelu<1536> relu(false);
    for (int sample = 0; sample < 128; ++sample) {
        for (int i = 0; i < 1536; ++i) {
            reluInput[i] = static_cast<int32_t>(next() % 2001u) - 1000;
        }
        relu.execute(reluInput, reluOutput, 255.0f);
        for (int i = 0; i < 1536; ++i) {
            const uint8_t expected = static_cast<uint8_t>(std::clamp(reluInput[i], 0, 255));
            if (reluOutput[i] != expected) {
                std::fprintf(stderr, "NEON ReLU mismatch sample=%d index=%d expected=%u actual=%u\n",
                             sample, i, static_cast<unsigned>(expected), static_cast<unsigned>(reluOutput[i]));
                return 1;
            }
        }
    }
    // Exercise NEON incremental int16 feature accumulation and removal.
    using FirstLayer = Layer::Linear<int16_t, 768, 768>;
    auto firstLayer = std::make_unique<FirstLayer>();
    std::fill(std::begin(firstLayer->biases), std::end(firstLayer->biases), int16_t{0});
    constexpr int whiteFeatureRow = 5;
    constexpr int blackFeatureRow = 64 + (5 ^ 56);
    for (int j = 0; j < 768; ++j) {
        const int16_t value = static_cast<int16_t>((j % 17) - 8);
        firstLayer->weights[whiteFeatureRow * 768 + j] = value;
        firstLayer->weights[blackFeatureRow * 768 + j] = static_cast<int16_t>(-value);
    }

    Accumulator<768, 768> accumulator;
    accumulator.Add(0, 5);
    accumulator.Accumulate(*firstLayer, *firstLayer, false);
    const int16_t* white = accumulator.getOutputVectorWhite();
    const int16_t* black = accumulator.getOutputVectorBlack();
    for (int j = 0; j < 768; ++j) {
        const int16_t expectedWhite = static_cast<int16_t>((j % 17) - 8);
        const int16_t expectedBlack = static_cast<int16_t>(-expectedWhite);
        if (white[j] != expectedWhite || black[j] != expectedBlack) {
            std::fprintf(stderr, "NEON accumulator add mismatch index=%d\n", j);
            return 1;
        }
    }
    accumulator.Remove(0, 5);
    accumulator.Accumulate(*firstLayer, *firstLayer, false);
    for (int j = 0; j < 768; ++j) {
        if (white[j] != 0 || black[j] != 0) {
            std::fprintf(stderr, "NEON accumulator remove mismatch index=%d\n", j);
            return 1;
        }
    }

    std::puts("NEON dense arithmetic: 512/512 cases matched scalar saturating reference");
    std::puts("NEON ReLU arithmetic: 128/128 vectors matched scalar clamp reference");
    std::puts("NEON accumulator add/remove: 768/768 lanes matched scalar reference");
    return 0;
}
