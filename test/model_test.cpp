// The port against the reference server's numbers (SDD-43 TC02, QA01).
//   model-test <golden dir> <vqvae32.onnx>

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

#include <nlohmann/json.hpp>

#include "check.hpp"
#include "features.hpp"
#include "vqvae.hpp"

using namespace esca::aiserver;

static std::string g_dir, g_model;

namespace {
std::string slurp(const std::string &p)
{
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), {});
}
template <typename T> std::vector<T> load(const std::string &p)
{
    const std::string s = slurp(p);
    std::vector<T> v(s.size() / sizeof(T));
    std::memcpy(v.data(), s.data(), v.size() * sizeof(T));
    return v;
}
} // namespace

TEST("gammatone features match the reference to 1e-4")
{
    const FeatureSpec spec;
    for (int i = 0; i < 5; ++i) {
        const auto pcm = load<int16_t>(g_dir + "/clip" + std::to_string(i) + ".raw");
        const auto want = load<float>(g_dir + "/clip" + std::to_string(i) + ".feat");
        const auto got = extract(pcm, spec);
        CHECK(got.size() == 1024 && want.size() == 1024);
        double worst = 0;
        for (std::size_t k = 0; k < std::min(got.size(), want.size()); ++k)
            worst = std::max(worst, std::fabs(double(got[k]) - want[k]));
        std::printf("  clip%d feature max error %.2e\n", i, worst);
        CHECK(worst <= 1e-4);
    }
}

TEST("scores match the reference to 1e-3 on five clips")
{
    const VqVae model(g_model);
    const auto golden = nlohmann::json::parse(slurp(g_dir + "/golden.json"));
    const FeatureSpec spec;
    for (int i = 0; i < 5; ++i) {
        const std::string key = "clip" + std::to_string(i);
        const auto pcm = load<int16_t>(g_dir + "/" + key + ".raw");
        const double want = golden[key]["score"].get<double>();
        const double got = model.score(extract(pcm, spec));
        std::printf("  %s (%s) score %.6f, reference %.6f\n", key.c_str(), golden[key]["name"].get<std::string>().c_str(), got, want);
        CHECK(std::fabs(got - want) <= 1e-3);
    }
}

TEST("a file that is not this network is refused")
{
    std::ofstream(g_dir + "/../not-a-model.onnx") << "nonsense";
    CHECK_THROWS(VqVae(g_dir + "/../not-a-model.onnx"));
    std::remove((g_dir + "/../not-a-model.onnx").c_str());
}

int main(int argc, char **argv)
{
    g_dir = argc > 1 ? argv[1] : "test/golden";
    g_model = argc > 2 ? argv[2] : "/usr/share/esca/models/vqvae32.onnx";
    return check::run_all();
}
