// Getting int16 mono samples out of what the board sent (SDD-43
// AudioDecode, port of the reference server's audio.py).

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace esca::aiserver {

struct AudioError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Interleaved channels are averaged to mono.
std::vector<int16_t> fromRaw(const std::string &payload, unsigned channels = 1);
/// (mono samples, rate). A zero or oversized data size takes what follows (TC04).
std::pair<std::vector<int16_t>, uint32_t> fromWav(const std::string &payload);
/// A WAV (by magic or content type) or raw s16le at the declared rate.
std::pair<std::vector<int16_t>, uint32_t> decode(const std::string &payload, const std::string &contentType,
                                                std::optional<uint32_t> declaredRate);
/// Trim or zero-pad to exactly `samples`.
std::vector<int16_t> fitToLength(std::vector<int16_t> pcm, std::size_t samples);
/// For speech only: to 16 kHz float in −1..1.
std::vector<float> toSpeechInput(const std::vector<int16_t> &pcm, uint32_t rate);
/// A 16-bit mono WAV file in memory.
std::string wav(const std::vector<int16_t> &pcm, uint32_t rate);

} // namespace esca::aiserver
