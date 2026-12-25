// The HTTP front, the decoder and the corpus, without models.

#include <filesystem>

#include "audio.hpp"
#include "check.hpp"
#include "corpus.hpp"
#include "http.hpp"

using namespace esca::aiserver;
namespace fs = std::filesystem;

TEST("requests parse: keep-alive pipelining, chunked bodies, caps")
{
    std::string buf = "POST /v1/anomaly/infer?x=1 HTTP/1.1\r\nHost: h\r\nX-Sample-Rate: 44100\r\nContent-Length: 4\r\n\r\nabcd"
                      "GET /v1/health HTTP/1.1\r\n\r\n";
    http::Request r;
    CHECK(http::parseRequest(buf, r, 100) && r.method == "POST" && r.path == "/v1/anomaly/infer" && r.query == "x=1");
    CHECK(r.body == "abcd" && *r.header("x-sample-rate") == "44100");
    CHECK(http::parseRequest(buf, r, 100) && r.path == "/v1/health" && buf.empty());
    buf = "POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc";
    CHECK(!http::parseRequest(buf, r, 100)); // incomplete
    buf = "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n";
    CHECK(http::parseRequest(buf, r, 100) && r.body == "abcde");
    buf = "POST /x HTTP/1.1\r\nContent-Length: 1000\r\n\r\n";
    bool tooBig = false;
    try {
        http::parseRequest(buf, r, 100);
    } catch (const std::length_error &) {
        tooBig = true;
    }
    CHECK(tooBig);
    buf = "garbage\r\n\r\n";
    CHECK_THROWS(http::parseRequest(buf, r, 100));
    const std::string out = http::formatResponse(http::Response::error(503, "no model"), true);
    CHECK(out.rfind("HTTP/1.1 503 Service Unavailable\r\n", 0) == 0 && out.find("{\"detail\":\"no model\"}") != std::string::npos);
}

TEST("multipart form data")
{
    const std::string body = "--XyZ\r\nContent-Disposition: form-data; name=\"machine\"\r\n\r\npump-3\r\n"
                             "--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\nbin\r\n"
                             "--XyZ--\r\n";
    const auto p = http::parseMultipart(body, "multipart/form-data; boundary=XyZ");
    CHECK(p.at("machine").content == "pump-3" && p.at("file").filename == "a.wav" && p.at("file").content == "RIFF\r\nbin");
}

TEST("WAV decoding: stereo to mono, broken data sizes, raw needs a rate")
{
    const std::vector<int16_t> stereo { 100, 300, -100, -301 };
    std::string w = wav({ 1, 2, 3 }, 16000);
    auto [pcm, rate] = fromWav(w);
    CHECK(rate == 16000 && pcm == (std::vector<int16_t> { 1, 2, 3 }));
    std::string broken = w;
    broken[40] = broken[41] = broken[42] = broken[43] = 0; // data size 0: the Qt recorder's files
    CHECK(fromWav(broken).first.size() == 3);
    const std::string raw(reinterpret_cast<const char *>(stereo.data()), 8);
    CHECK((fromRaw(raw, 2) == std::vector<int16_t> { 200, -200 }));
    CHECK_THROWS(decode(raw, "application/octet-stream", std::nullopt));
    CHECK(decode(raw, "application/octet-stream", 44100).second == 44100);
    CHECK_THROWS(fromWav("RIFF....WAVEjunk"));
    CHECK(fitToLength({ 1, 2 }, 4).size() == 4 && fitToLength({ 1, 2, 3 }, 2).size() == 2);
    CHECK(toSpeechInput(std::vector<int16_t>(44100, 1000), 44100).size() == 16000);
}

TEST("corpus: file and manifest before the reply; stats; forwarding in order")
{
    const fs::path d = fs::temp_directory_path() / "esca-aiserver-corpus";
    fs::remove_all(d);
    Corpus c(d.string());
    const auto r1 = c.save(wav(std::vector<int16_t>(100), 100), "pump/../3", "normal", 100, 1.0, 0, "hw:1", 0);
    c.save(wav(std::vector<int16_t>(50), 100), "pump-3", "abnormal", 100, 0.5, 0, "", 0);
    CHECK(r1["stored"].get<std::string>().rfind("pump..3/normal/", 0) == 0 && fs::exists(d / r1["stored"].get<std::string>()));
    const auto s = c.stats();
    CHECK(s["clips"] == 2 && s["by_machine"]["pump-3"]["abnormal"] == 1 && s["seconds"] == 1.5);
    int calls = 0;
    CHECK(c.forward([&](const std::string &, const nlohmann::json &) { return ++calls == 1; }) == 1); // the second fails
    CHECK(!fs::exists(d / r1["stored"].get<std::string>()));
    CHECK(c.forward([&](const std::string &, const nlohmann::json &row) { return row["label"] == "abnormal"; }) == 1);
    CHECK(c.forward([&](const std::string &, const nlohmann::json &) { return true; }) == 0);
    CHECK(safeName("", "x") == "x" && safeName("a b/c", "x") == "abc");
}

int main() { return check::run_all(); }
