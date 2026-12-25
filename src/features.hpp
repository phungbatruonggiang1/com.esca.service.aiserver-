// What the anomaly model was trained on (SDD-43 Gammatone, SDD-07 §7): every
// constant here comes from the training pipeline, through the reference
// server's features.py, and a changed one invalidates the calibrated
// threshold.
//
//   gtgram(audio, 44100, 0.12, 0.06, 32, 100) on the raw int16 values,
//   then flipud(20·log10(g + 1e-9)), normalised over −23.1452…51.6774 dB
//   and clipped to 0..1: one 32×32 image.

#pragma once

#include <cstdint>
#include <vector>

namespace esca::aiserver {

struct FeatureSpec {
    uint32_t sampleRate = 44100;
    uint32_t channels = 1;
    double seconds = 2.0;
    double windowTime = 0.12, hopTime = 0.06;
    uint32_t bands = 32;
    double fMin = 100;
    double dbMin = -23.14520263671875, dbMax = 51.67738342285156;
    uint32_t samples() const { return static_cast<uint32_t>(sampleRate * seconds); }
};

/// The gammatone "spectrogram": bands × columns, row 0 the highest band as
/// in the Python gammatone package (before the flip).
std::vector<std::vector<double>> gtgram(const std::vector<double> &wave, double fs, double windowTime, double hopTime,
                                        unsigned channels, double fMin);

/// One feature image, row-major bands × columns (32 × 32), values 0..1.
std::vector<float> extract(const std::vector<int16_t> &pcm, const FeatureSpec &spec);

} // namespace esca::aiserver
