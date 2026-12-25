// The corpus (SDD-43 CorpusStore, FR05): an uploaded clip is written, then
// its manifest line, and only then answered, because the board deletes its
// own copy on the strength of the reply. Clips are forwarded to the remote
// server later, oldest first; a forwarded clip is removed here.

#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

namespace esca::aiserver {

/// Letters, digits, '-', '_' and '.', as the reference server keeps names.
std::string safeName(const std::string &value, const std::string &fallback);

class Corpus {
public:
    explicit Corpus(std::string root);
    /// Returns {"stored", "bytes", "seconds"} like the reference server.
    nlohmann::json save(const std::string &wav, const std::string &machine, const std::string &label, uint32_t rate,
                        double seconds, uint64_t startedNs, const std::string &device, uint64_t dropped);
    nlohmann::json stats() const;

    /// Sends what has not been forwarded through `upload(path, row)`, which
    /// returns true once the remote has it. Returns how many went.
    std::size_t forward(const std::function<bool(const std::string &path, const nlohmann::json &row)> &upload);

private:
    std::string root_;
    mutable std::mutex m_;
};

} // namespace esca::aiserver
