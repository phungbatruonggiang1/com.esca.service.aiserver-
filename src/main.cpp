// esca-aiserverd: the AI server's HTTP contract served on the board
// (SDD-43; endpoints and numbers as the remote server, SDD-07 §6–§7).
//
//   GET  /v1/health          models and their states, the corpus
//   GET  /v1/anomaly/model   the contract the board records at
//   POST /v1/anomaly/infer   one 2 s clip → verdict
//   POST /v1/data/upload     a labelled clip for the corpus (multipart)
//   GET  /v1/data/stats      the corpus by machine and label
//   POST /v1/stt             WAV → text           (503 at L2)
//   POST /v1/tts             {"text"} → WAV       (503 at L2)
//
// D-Bus vn.sparc.esca.AiServer1 is only its presence for esca-healthd
// (state, watchdog) and GetHealth() → the same JSON as /v1/health.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>

#include <nlohmann/json.hpp>

#include <esca/ai/client.hpp>
#include <esca/core/core.hpp>

#include "audio.hpp"
#include "corpus.hpp"
#include "features.hpp"
#include "http.hpp"
#include "speech.hpp"
#include "vqvae.hpp"

using namespace esca;
using namespace esca::aiserver;
using nlohmann::json;
using http::Request;
using http::Response;

namespace {

constexpr double kLengthSlack = 0.1; // seconds, as the reference server

std::optional<uint32_t> headerInt(const Request &r, const char *name)
{
    const auto v = r.header(name);
    if (!v || v->empty())
        return std::nullopt;
    try {
        return static_cast<uint32_t>(std::stoul(*v));
    } catch (const std::exception &) {
        throw AudioError(std::string(name) + " is not a number");
    }
}

} // namespace

int main(int argc, char **argv)
try {
    Service svc({ "aiserver", "vn.sparc.esca.AiServer1" }, argc, argv);
    const auto &cfg = svc.config();

    const std::string listen = cfg.get("server.listen", "127.0.0.1:8099");
    const std::string token = cfg.get("server.token");
    const bool loopbackOnly = listen.rfind("127.", 0) == 0;
    // On the LAN only with a token (QA03).
    if (!loopbackOnly && token.empty())
        throw std::runtime_error("listening on " + listen + " needs [server] token");

    FeatureSpec spec;
    const double threshold = std::stod(cfg.get("models.threshold", "0.35"));
    const std::string modelPath = cfg.get("models.model", "/usr/share/esca/models/vqvae32.onnx");
    std::unique_ptr<VqVae> model;
    std::string modelError;
    try {
        model = std::make_unique<VqVae>(modelPath);
    } catch (const std::exception &e) {
        modelError = e.what();
        ESCA_ERROR("anomaly model: %s", e.what());
    }
    const int threads = static_cast<int>(cfg.getInt("models.threads", 4));
    Stt stt(cfg.get("models.stt_model", "/usr/share/esca/models/whisper/ggml-base.en.bin"), threads, cfg.get("models.stt_language", "en"));
    Tts tts(cfg.get("models.tts_voice", "en-us"), cfg.get("models.tts_data"));
    Corpus corpus(cfg.get("corpus.dir", "/var/lib/esca/corpus-in"));
    std::atomic<bool> speechOff { false };

    auto describe = [&] {
        return json { { "model", std::filesystem::path(modelPath).filename().string() },
                      { "input", "input_1" },
                      { "output", "output_1" },
                      { "threshold", threshold },
                      { "sample_rate", spec.sampleRate },
                      { "channels", spec.channels },
                      { "seconds", spec.seconds },
                      { "samples", spec.samples() },
                      { "format", "s16le" },
                      { "feature",
                        { { "type", "gammatone" }, { "bands", spec.bands }, { "f_min", int(spec.fMin) }, { "window_time", spec.windowTime },
                          { "hop_time", spec.hopTime }, { "db_min", spec.dbMin }, { "db_max", spec.dbMax } } },
                      { "backend", "cpu" } };
    };
    auto health = [&] {
        json s = stt.status(), t = tts.status();
        if (speechOff)
            s["error"] = t["error"] = "unloaded at protection level L2";
        return json { { "status", model ? "ok" : "degraded" },
                      { "anomaly_model", model ? describe() : json(nullptr) },
                      { "model_error", modelError.empty() ? json(nullptr) : json(modelError) },
                      { "stt", s },
                      { "tts", t },
                      { "dataset", corpus.stats() } };
    };

    auto handle = [&](const Request &r) -> Response {
        if (!loopbackOnly && r.peer != "127.0.0.1") {
            const std::string auth = r.header("authorization").value_or("");
            if (auth != "Bearer " + token && r.header("x-esca-token").value_or("") != token)
                return Response::error(401, "a token is required off the board");
        }
        const std::string type = r.header("content-type").value_or("");
        try {
            if (r.path == "/v1/health" && r.method == "GET")
                return Response::json(200, health().dump());
            if (r.path == "/v1/anomaly/model" && r.method == "GET")
                return model ? Response::json(200, describe().dump()) : Response::error(503, modelError.empty() ? "no model loaded" : modelError);
            if (r.path == "/v1/anomaly/infer" && r.method == "POST") {
                if (!model)
                    return Response::error(503, modelError.empty() ? "no model loaded" : modelError);
                if (r.body.empty())
                    return Response::error(400, "empty body");
                auto [pcm, rate] = decode(r.body, type, headerInt(r, "x-sample-rate"));
                if (rate != spec.sampleRate)
                    return Response::error(400, "this model expects " + std::to_string(spec.sampleRate) + " Hz, got " + std::to_string(rate) +
                                                    ". Fetch /v1/anomaly/model and record at that rate.");
                if (std::fabs(double(pcm.size()) - spec.samples()) / spec.sampleRate > kLengthSlack)
                    return Response::error(400, "expected about " + std::to_string(spec.seconds).substr(0, 3) + "s (" +
                                                    std::to_string(spec.samples()) + " samples), got " + std::to_string(pcm.size()) + " samples");
                const auto t0 = std::chrono::steady_clock::now();
                const double score = model->score(extract(fitToLength(std::move(pcm), spec.samples()), spec));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const auto seq = headerInt(r, "x-sequence");
                return Response::json(200, json({ { "anomaly", score > threshold },
                                                  { "score", score },
                                                  { "threshold", threshold },
                                                  { "inference_ms", std::round(ms * 100) / 100 },
                                                  { "sequence", seq ? json(*seq) : json(nullptr) } })
                                               .dump());
            }
            if (r.path == "/v1/data/upload" && r.method == "POST") {
                const auto parts = http::parseMultipart(r.body, type);
                const auto file = parts.find("file");
                if (file == parts.end() || file->second.content.empty())
                    return Response::error(400, "empty file");
                std::pair<std::vector<int16_t>, uint32_t> decoded;
                try {
                    decoded = fromWav(file->second.content);
                } catch (const AudioError &e) {
                    return Response::error(400, std::string("upload must be a WAV: ") + e.what());
                }
                auto field = [&](const char *k, const char *fallback) {
                    const auto it = parts.find(k);
                    return it == parts.end() ? std::string(fallback) : it->second.content;
                };
                const double seconds = decoded.second ? std::round(double(decoded.first.size()) / decoded.second * 1000) / 1000 : 0;
                return Response::json(200, corpus.save(file->second.content, field("machine", "unknown"), field("label", "unlabelled"),
                                                       decoded.second, seconds, std::stoull(field("started_ns", "0")), field("device", ""),
                                                       std::stoull(field("dropped", "0")))
                                               .dump());
            }
            if (r.path == "/v1/data/stats" && r.method == "GET")
                return Response::json(200, corpus.stats().dump());
            if (r.path == "/v1/stt" && r.method == "POST") {
                if (speechOff)
                    return Response::error(503, "throttled: speech models are unloaded at protection level L2");
                if (r.body.empty())
                    return Response::error(400, "empty body");
                auto [pcm, rate] = decode(r.body, type, headerInt(r, "x-sample-rate"));
                if (pcm.size() < rate * 0.2)
                    return Response::error(400, "clip is too short to contain speech");
                Transcript t;
                try {
                    t = stt.transcribe(toSpeechInput(pcm, rate));
                } catch (const std::runtime_error &e) {
                    return Response::error(503, e.what());
                }
                return Response::json(200, json({ { "text", t.text },
                                                  { "language", t.language },
                                                  { "confidence", t.confidence },
                                                  { "ms", std::round(t.ms * 10) / 10 },
                                                  { "seconds", std::round(double(pcm.size()) / rate * 100) / 100 } })
                                               .dump());
            }
            if (r.path == "/v1/tts" && r.method == "POST") {
                if (speechOff)
                    return Response::error(503, "throttled: speech models are unloaded at protection level L2");
                json body;
                try {
                    body = json::parse(r.body.empty() ? "{}" : r.body);
                } catch (const json::exception &) {
                    return Response::error(400, "body must be JSON");
                }
                std::string text = body.value("text", "");
                text.erase(0, text.find_first_not_of(" \t\n"));
                if (text.empty())
                    return Response::error(400, "nothing to say");
                if (text.size() > 1000)
                    return Response::error(400, "text is too long; split it into sentences");
                Response w;
                try {
                    w.body = tts.synthesise(text);
                } catch (const std::runtime_error &e) {
                    return Response::error(503, e.what());
                }
                w.contentType = "audio/wav";
                return w;
            }
            return Response::error(404, "Not Found");
        } catch (const AudioError &e) {
            return Response::error(400, e.what());
        } catch (const std::invalid_argument &e) {
            return Response::error(400, e.what());
        }
    };

    http::Server server(listen, handle, static_cast<unsigned>(cfg.getInt("server.threads", 4)),
                        static_cast<std::size_t>(cfg.getInt("server.max_body_mb", 10)) << 20);
    ESCA_INFO("serving on %s (port %u), anomaly model %s", listen.c_str(), server.port(), model ? "loaded" : "unavailable");
    if (!model)
        svc.setState(ServiceState::Degraded, "anomaly model: " + modelError);

    // L2: the speech models go, the anomaly model stays (QA04).
    LevelWatcher levels(svc.bus(), [&](int level, int, const std::vector<std::string> &) {
        const bool off = level >= 2;
        if (off && !speechOff) {
            stt.unload();
            tts.unload();
            ESCA_EVENT(log::Level::Warning, "speech-unloaded", "speech models unloaded at L%d", level);
        }
        speechOff = off;
    });

    auto object = sdbus::createObject(svc.bus(), svc.objectPath());
    object->addVTable(sdbus::registerMethod("GetHealth").implementedAs([&] { return health().dump(); })).forInterface(svc.interfaceName());

    // Corpus clips go on to the remote server when it answers.
    const std::string remote = cfg.get("forward.remote");
    std::unique_ptr<ai::AiClient> forwarder;
    if (!remote.empty())
        forwarder = std::make_unique<ai::AiClient>(ai::ServerConfig { remote, 30000, 3000 });
    std::thread forwarding;
    std::atomic<bool> forwardBusy { false };
    svc.every(std::chrono::seconds(cfg.getInt("forward.interval_s", 60)), [&] {
        if (!forwarder || forwardBusy.exchange(true))
            return;
        if (forwarding.joinable())
            forwarding.join();
        forwarding = std::thread([&] {
            const std::size_t n = corpus.forward([&](const std::string &path, const json &row) {
                ai::ClipMeta meta;
                meta.machine = row.value("machine", "unknown");
                meta.label = row.value("label", "unlabelled");
                meta.device = row.value("device", "");
                meta.started_ns = row.value("started_ns", 0ull);
                meta.dropped = row.value("dropped", 0ull);
                std::string error;
                return forwarder->upload(path, meta, error);
            });
            if (n)
                ESCA_INFO("forwarded %zu corpus clip(s) to %s", n, remote.c_str());
            forwardBusy = false;
        });
    });

    const int r = svc.run();
    if (forwarding.joinable())
        forwarding.join();
    return r;
} catch (const std::exception &e) {
    std::fprintf(stderr, "esca-aiserverd: fatal: %s\n", e.what());
    return 1;
}
