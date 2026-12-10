
#ifndef RELU_H
#define RELU_H


#include "activation.h"
#include <algorithm>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

template <int size>
struct CRelu {
    ActivationTrainer<int32_t, size>* trainer = nullptr;
    float scale;

    CRelu(bool training) {
        if (training) {
            trainer = new (static_cast<std::align_val_t>(64)) ActivationTrainer<int32_t, size>;
        }
    }

    ~CRelu() {
        if (trainer) {
            delete trainer;
        }
    };

    void execute(const int32_t* const inputs, uint8_t* outputs, float scale);
    void execute(const int16_t* const inputs, uint8_t* outputs, float scale);
    const float* backward(const float* const err);
};


template <int size>
void CRelu<size>::execute(const int32_t* const inputVector, uint8_t* outputVector, float scale) {

    if (trainer) {
        for (int i = 0; i < size; i++) {
            trainer->backwardVector[i] = inputVector[i];
        }
    }

#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t upper = vdupq_n_s32(static_cast<int32_t>(scale));
    int i = 0;
    for (; i + 8 <= size; i += 8) {
        int32x4_t lo = vmaxq_s32(vld1q_s32(inputVector + i), zero);
        int32x4_t hi = vmaxq_s32(vld1q_s32(inputVector + i + 4), zero);
        lo = vminq_s32(lo, upper);
        hi = vminq_s32(hi, upper);
        const int16x4_t lo16 = vqmovn_s32(lo);
        const int16x4_t hi16 = vqmovn_s32(hi);
        vst1_u8(outputVector + i, vqmovun_s16(vcombine_s16(lo16, hi16)));
    }
    for (; i < size; ++i) {
        outputVector[i] = std::clamp(inputVector[i], 0, static_cast<int>(scale));
    }
#else
    for (int i = 0; i < size; i++) {
        outputVector[i] = std::clamp(inputVector[i], 0, static_cast<int>(scale));
    }
#endif

}


template <int size>
void CRelu<size>::execute(const int16_t* const inputVector, uint8_t* outputVector, float scale) {

    if (trainer) {
        for (int i = 0; i < size; i++) {
            trainer->backwardVector[i] = inputVector[i];
        }
    }

    for (int i = 0; i < size; i++) {
        outputVector[i] = std::clamp(inputVector[i], static_cast<int16_t>(0), static_cast<int16_t>(scale));
    }
    
}


template <int size>
const float* CRelu<size>::backward(const float* const err) {
    for (int i = 0; i < size; i++) {
        trainer->grad[i] = (trainer->backwardVector[i] > 0 && trainer->backwardVector[i] <= 255)? err[i] : 0.0;
    }

    return trainer->grad;
}

#endif