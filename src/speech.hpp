// Speech models (SDD-43 SpeechModels): whisper.cpp for STT and eSpeak for
// TTS, each behind its own lock, loaded on first use and unloaded at L2
// (QA04). A build without one of them answers 503 for it and says why in
// /v1/health; the anomaly endpoints do not depend on either.

#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace esca::aiserver {

struct Transcript {
    std::string text, language;
    double confidence = 0, ms = 0;
};

class Stt {
public:
    Stt(std::string modelPath, int threads, std::string language);
    ~Stt();
    nlohmann::json status() const;
    /// 16 kHz mono float. Throws std::runtime_error (→ 503) when unavailable.
    Transcript transcribe(const std::vector<float> &pcm16k);
    void unload();
    static bool built();

private:
    bool load(); // under lock
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string path_, language_;
    int threads_;
    mutable std::mutex m_;
    std::string error_;
    bool loaded_ = false;
};

class Tts {
public:
    Tts(std::string voice, std::string dataPath);
    ~Tts();
    nlohmann::json status() const;
    /// A WAV file in memory. Throws std::runtime_error (→ 503) when unavailable.
    std::string synthesise(const std::string &text);
    void unload();
    static bool built();

private:
    std::string voice_, data_;
    mutable std::mutex m_;
    std::string error_;
    bool loaded_ = false;
    int rate_ = 0;
};

} // namespace esca::aiserver
