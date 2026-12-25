#include "audio.hpp"

#include <cmath>
#include <cstring>

namespace esca::aiserver {

namespace {
uint32_t u32(const std::string &s, std::size_t at)
{
    uint32_t v;
    std::memcpy(&v, s.data() + at, 4);
    return v;
}
uint16_t u16(const std::string &s, std::size_t at)
{
    uint16_t v;
    std::memcpy(&v, s.data() + at, 2);
    return v;
}
} // namespace

std::vector<int16_t> fromRaw(const std::string &payload, unsigned channels)
{
    if (payload.size() % 2)
        throw AudioError("raw s16le payload has an odd byte count");
    const std::size_t n = payload.size() / 2;
    const auto *s = reinterpret_cast<const int16_t *>(payload.data());
    if (channels <= 1)
        return std::vector<int16_t>(s, s + n);
    if (n % channels)
        throw AudioError("sample count is not a multiple of the channel count");
    std::vector<int16_t> out(n / channels);
    for (std::size_t f = 0; f < out.size(); ++f) {
        double sum = 0;
        for (unsigned c = 0; c < channels; ++c)
            sum += s[f * channels + c];
        // numpy's mean then astype(int16) truncates toward zero.
        out[f] = static_cast<int16_t>(sum / channels);
    }
    return out;
}

std::pair<std::vector<int16_t>, uint32_t> fromWav(const std::string &p)
{
    if (p.size() < 12 || p.compare(0, 4, "RIFF") != 0 || p.compare(8, 4, "WAVE") != 0)
        throw AudioError("not a RIFF/WAVE payload");
    std::size_t at = 12;
    uint32_t rate = 0;
    unsigned channels = 1;
    std::string data;
    bool haveData = false;
    while (at + 8 <= p.size()) {
        const std::string id = p.substr(at, 4);
        const uint32_t size = u32(p, at + 4);
        at += 8;
        if (id == "fmt ") {
            if (size < 16 || at + 16 > p.size())
                throw AudioError("truncated fmt chunk");
            if (u16(p, at) != 1)
                throw AudioError("only uncompressed PCM is supported");
            channels = u16(p, at + 2);
            rate = u32(p, at + 4);
            const uint16_t bits = u16(p, at + 14);
            if (bits != 16)
                throw AudioError("only 16-bit samples are supported, got " + std::to_string(bits));
        } else if (id == "data") {
            const std::size_t rest = p.size() - at;
            data = (size == 0 || size > rest) ? p.substr(at) : p.substr(at, size);
            haveData = true;
            break;
        }
        at += size + (size & 1);
    }
    if (!rate || !haveData || data.empty())
        throw AudioError("no fmt or data chunk");
    return { fromRaw(data, channels), rate };
}

std::pair<std::vector<int16_t>, uint32_t> decode(const std::string &payload, const std::string &contentType,
                                                std::optional<uint32_t> declaredRate)
{
    if (payload.compare(0, 4, "RIFF") == 0 || contentType.find("wav") != std::string::npos)
        return fromWav(payload);
    if (!declaredRate)
        throw AudioError("raw PCM needs its sample rate; send X-Sample-Rate or upload a WAV");
    return { fromRaw(payload), *declaredRate };
}

std::vector<int16_t> fitToLength(std::vector<int16_t> pcm, std::size_t samples)
{
    pcm.resize(samples, 0);
    return pcm;
}

std::vector<float> toSpeechInput(const std::vector<int16_t> &pcm, uint32_t rate)
{
    const uint32_t out = 16000;
    std::vector<float> f;
    if (rate == out || rate == 0) {
        f.reserve(pcm.size());
        for (int16_t s : pcm)
            f.push_back(s / 32768.0f);
        return f;
    }
    // Averaged over each output interval (a box filter), then linear: enough
    // for speech, which is what this is for.
    const double step = double(rate) / out;
    const std::size_t n = static_cast<std::size_t>(pcm.size() / step);
    f.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t a = static_cast<std::size_t>(i * step), b = std::min(pcm.size(), static_cast<std::size_t>((i + 1) * step));
        double sum = 0;
        for (std::size_t k = a; k < std::max(b, a + 1) && k < pcm.size(); ++k)
            sum += pcm[k];
        f[i] = static_cast<float>(sum / double(std::max<std::size_t>(b - a, 1)) / 32768.0);
    }
    return f;
}

std::string wav(const std::vector<int16_t> &pcm, uint32_t rate)
{
    std::string out;
    auto put32 = [&](uint32_t v) { out.append(reinterpret_cast<const char *>(&v), 4); };
    auto put16 = [&](uint16_t v) { out.append(reinterpret_cast<const char *>(&v), 2); };
    const uint32_t bytes = static_cast<uint32_t>(pcm.size() * 2);
    out += "RIFF";
    put32(36 + bytes);
    out += "WAVEfmt ";
    put32(16);
    put16(1);
    put16(1);
    put32(rate);
    put32(rate * 2);
    put16(2);
    put16(16);
    out += "data";
    put32(bytes);
    out.append(reinterpret_cast<const char *>(pcm.data()), bytes);
    return out;
}

} // namespace esca::aiserver
