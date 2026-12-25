#include "speech.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>

#include "audio.hpp"

#ifdef ESCA_AISERVER_WHISPER
#include <whisper.h>
#endif
#ifdef ESCA_AISERVER_ESPEAK
#include <espeak/speak_lib.h>
#endif

namespace esca::aiserver {

// --- STT --------------------------------------------------------------------

struct Stt::Impl {
#ifdef ESCA_AISERVER_WHISPER
    whisper_context *ctx = nullptr;
#endif
};

Stt::Stt(std::string modelPath, int threads, std::string language)
    : impl_(std::make_unique<Impl>()), path_(std::move(modelPath)), language_(std::move(language)), threads_(threads)
{
}

Stt::~Stt()
{
    unload();
}

bool Stt::built()
{
#ifdef ESCA_AISERVER_WHISPER
    return true;
#else
    return false;
#endif
}

nlohmann::json Stt::status() const
{
    std::lock_guard<std::mutex> l(m_);
    return { { "engine", "whisper.cpp" }, { "model", path_ }, { "built", built() }, { "loaded", loaded_ },
             { "error", error_.empty() ? nlohmann::json(nullptr) : nlohmann::json(error_) } };
}

bool Stt::load()
{
    if (loaded_)
        return true;
#ifdef ESCA_AISERVER_WHISPER
    whisper_context_params p = whisper_context_default_params();
    impl_->ctx = whisper_init_from_file_with_params(path_.c_str(), p);
    if (!impl_->ctx) {
        error_ = "cannot load " + path_;
        return false;
    }
    loaded_ = true;
    error_.clear();
    return true;
#else
    error_ = "this build has no whisper.cpp";
    return false;
#endif
}

Transcript Stt::transcribe(const std::vector<float> &pcm)
{
    std::lock_guard<std::mutex> l(m_);
    if (!load())
        throw std::runtime_error(error_);
    Transcript t;
#ifdef ESCA_AISERVER_WHISPER
    const auto t0 = std::chrono::steady_clock::now();
    whisper_full_params wp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wp.n_threads = threads_;
    wp.language = language_.c_str();
    wp.print_progress = false;
    wp.print_realtime = false;
    wp.print_timestamps = false;
    wp.no_context = true;
    if (whisper_full(impl_->ctx, wp, pcm.data(), static_cast<int>(pcm.size())) != 0)
        throw std::runtime_error("whisper failed on this clip");
    double psum = 0;
    int pn = 0;
    for (int s = 0; s < whisper_full_n_segments(impl_->ctx); ++s) {
        t.text += whisper_full_get_segment_text(impl_->ctx, s);
        for (int k = 0; k < whisper_full_n_tokens(impl_->ctx, s); ++k) {
            psum += whisper_full_get_token_p(impl_->ctx, s, k);
            ++pn;
        }
    }
    const auto a = t.text.find_first_not_of(' ');
    t.text = a == std::string::npos ? "" : t.text.substr(a);
    t.language = language_;
    t.confidence = pn ? psum / pn : 0;
    t.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#else
    (void)pcm;
#endif
    return t;
}

void Stt::unload()
{
    std::lock_guard<std::mutex> l(m_);
#ifdef ESCA_AISERVER_WHISPER
    if (impl_->ctx)
        whisper_free(impl_->ctx);
    impl_->ctx = nullptr;
#endif
    loaded_ = false;
}

// --- TTS --------------------------------------------------------------------

#ifdef ESCA_AISERVER_ESPEAK
namespace {
std::vector<int16_t> *g_out = nullptr; // eSpeak is one global engine; m_ serialises it
int collect(short *wav, int n, espeak_EVENT *)
{
    if (wav && g_out)
        g_out->insert(g_out->end(), wav, wav + n);
    return 0;
}
} // namespace
#endif

Tts::Tts(std::string voice, std::string dataPath) : voice_(std::move(voice)), data_(std::move(dataPath)) {}

Tts::~Tts()
{
    unload();
}

bool Tts::built()
{
#ifdef ESCA_AISERVER_ESPEAK
    return true;
#else
    return false;
#endif
}

nlohmann::json Tts::status() const
{
    std::lock_guard<std::mutex> l(m_);
    return { { "engine", "espeak" }, { "voice", voice_ }, { "built", built() }, { "loaded", loaded_ },
             { "error", error_.empty() ? nlohmann::json(nullptr) : nlohmann::json(error_) } };
}

std::string Tts::synthesise(const std::string &text)
{
    std::lock_guard<std::mutex> l(m_);
#ifdef ESCA_AISERVER_ESPEAK
    if (!loaded_) {
        rate_ = espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, data_.empty() ? nullptr : data_.c_str(), 0);
        if (rate_ <= 0) {
            error_ = "cannot start eSpeak";
            throw std::runtime_error(error_);
        }
        espeak_SetSynthCallback(collect);
        if (espeak_SetVoiceByName(voice_.c_str()) != EE_OK) {
            error_ = "no eSpeak voice " + voice_;
            throw std::runtime_error(error_);
        }
        loaded_ = true;
        error_.clear();
    }
    std::vector<int16_t> pcm;
    g_out = &pcm;
    const espeak_ERROR e = espeak_Synth(text.c_str(), text.size() + 1, 0, POS_CHARACTER, 0, espeakCHARS_UTF8, nullptr, nullptr);
    espeak_Synchronize();
    g_out = nullptr;
    if (e != EE_OK || pcm.empty())
        throw std::runtime_error("eSpeak could not say it");
    return wav(pcm, static_cast<uint32_t>(rate_));
#else
    (void)text;
    error_ = "this build has no TTS engine";
    throw std::runtime_error(error_);
#endif
}

void Tts::unload()
{
    std::lock_guard<std::mutex> l(m_);
#ifdef ESCA_AISERVER_ESPEAK
    if (loaded_)
        espeak_Terminate();
#endif
    loaded_ = false;
}

} // namespace esca::aiserver
