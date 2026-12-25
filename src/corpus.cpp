#include "corpus.hpp"

#include <cctype>
#include <cmath>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using nlohmann::json;

namespace esca::aiserver {

std::string safeName(const std::string &value, const std::string &fallback)
{
    std::string out;
    for (char c : value)
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.')
            out += c;
    while (!out.empty() && out.front() == '.')
        out.erase(0, 1);
    return out.empty() ? fallback : out.substr(0, 64);
}

Corpus::Corpus(std::string root) : root_(std::move(root))
{
    fs::create_directories(root_);
}

json Corpus::save(const std::string &wav, const std::string &machineIn, const std::string &labelIn, uint32_t rate, double seconds,
                  uint64_t startedNs, const std::string &device, uint64_t dropped)
{
    const std::string machine = safeName(machineIn, "unknown-machine"), label = safeName(labelIn, "unlabelled");
    const fs::path folder = fs::path(root_) / machine / label;
    fs::create_directories(folder);
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm {};
    gmtime_r(&t, &tm);
    char stamp[64];
    const long us = static_cast<long>(std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() % 1000000);
    std::snprintf(stamp, sizeof stamp, "%04d%02d%02d-%02d%02d%02d-%06ld", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour,
                  tm.tm_min, tm.tm_sec, us);
    const fs::path path = folder / (std::string(stamp) + ".wav");
    {
        std::ofstream out(path, std::ios::binary);
        out.write(wav.data(), static_cast<std::streamsize>(wav.size()));
        out.flush();
        if (!out)
            throw std::runtime_error("cannot store the clip");
    }
    char iso[40];
    std::strftime(iso, sizeof iso, "%Y-%m-%dT%H:%M:%S+00:00", &tm);
    const json row { { "machine", machine }, { "label", label }, { "sample_rate", rate }, { "channels", 1 },
                     { "seconds", seconds }, { "started_ns", startedNs }, { "device", device }, { "dropped", dropped },
                     { "received_utc", iso }, { "path", fs::relative(path, root_).string() }, { "bytes", wav.size() } };
    {
        // One line at a time: two uploads at once must not interleave a line.
        std::lock_guard<std::mutex> l(m_);
        std::ofstream m(fs::path(root_) / "manifest.jsonl", std::ios::app);
        m << row.dump() << '\n';
        m.flush();
        if (!m)
            throw std::runtime_error("cannot write the manifest");
    }
    return { { "stored", row["path"] }, { "bytes", wav.size() }, { "seconds", seconds } };
}

json Corpus::stats() const
{
    std::lock_guard<std::mutex> l(m_);
    json by = json::object();
    std::size_t total = 0;
    double seconds = 0;
    std::ifstream in(fs::path(root_) / "manifest.jsonl");
    std::string line;
    while (std::getline(in, line)) {
        json row;
        try {
            row = json::parse(line);
        } catch (const json::exception &) {
            continue;
        }
        const std::string m = row.value("machine", "?"), lb = row.value("label", "?");
        if (!by.contains(m))
            by[m] = json::object();
        by[m][lb] = by[m].value(lb, 0) + 1;
        ++total;
        seconds += row.value("seconds", 0.0);
    }
    return { { "clips", total }, { "seconds", std::round(seconds * 10) / 10 }, { "by_machine", by } };
}

std::size_t Corpus::forward(const std::function<bool(const std::string &, const json &)> &upload)
{
    // forwarded.offset: how many manifest lines have been sent already.
    const fs::path offsetFile = fs::path(root_) / "forwarded.offset";
    std::size_t done = 0, sent = 0;
    if (std::ifstream o(offsetFile); o)
        o >> done;
    std::vector<json> rows;
    {
        std::lock_guard<std::mutex> l(m_);
        std::ifstream in(fs::path(root_) / "manifest.jsonl");
        std::string line;
        while (std::getline(in, line))
            try {
                rows.push_back(json::parse(line));
            } catch (const json::exception &) {
                rows.push_back(json());
            }
    }
    for (std::size_t i = done; i < rows.size(); ++i) {
        if (!rows[i].is_null()) {
            const fs::path p = fs::path(root_) / rows[i].value("path", "");
            if (fs::exists(p)) {
                if (!upload(p.string(), rows[i]))
                    break; // try again later, in order
                std::error_code ec;
                fs::remove(p, ec);
                ++sent;
            }
        }
        done = i + 1;
        std::ofstream(offsetFile, std::ios::trunc) << done << '\n';
    }
    return sent;
}

} // namespace esca::aiserver
