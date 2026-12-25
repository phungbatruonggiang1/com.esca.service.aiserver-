#include "features.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace esca::aiserver {

namespace {

double roundHalfAway(double x)
{
    return (x < 0 ? -1.0 : 1.0) * std::floor(std::fabs(x) + 0.5);
}

/// erb_space(low, high, num): high to low, as gammatone.filters does.
std::vector<double> centreFreqs(double fs, unsigned num, double cutoff)
{
    const double earQ = 9.26449, minBw = 24.7;
    const double low = cutoff, high = fs / 2;
    std::vector<double> out(num);
    for (unsigned i = 1; i <= num; ++i) {
        const double fraction = double(i) / num;
        out[i - 1] = -earQ * minBw +
                     std::exp(fraction * (-std::log(high + earQ * minBw) + std::log(low + earQ * minBw))) * (high + earQ * minBw);
    }
    return out;
}

struct Coefs {
    double a0, a11, a12, a13, a14, a2, b0, b1, b2, gain;
};

Coefs makeErbFilter(double fs, double cf)
{
    using C = std::complex<double>;
    const double T = 1 / fs, earQ = 9.26449, minBw = 24.7;
    const double erb = cf / earQ + minBw;
    const double B = 1.019 * 2 * M_PI * erb;
    const double arg = 2 * cf * M_PI * T;
    const C vec = std::exp(C(0, 2 * arg));
    Coefs c {};
    c.a0 = T;
    c.a2 = 0;
    c.b0 = 1;
    c.b1 = -2 * std::cos(arg) / std::exp(B * T);
    c.b2 = std::exp(-2 * B * T);
    const double rtPos = std::sqrt(3 + std::pow(2.0, 1.5)), rtNeg = std::sqrt(3 - std::pow(2.0, 1.5));
    const double common = -T * std::exp(-(B * T));
    const double k11 = std::cos(arg) + rtPos * std::sin(arg), k12 = std::cos(arg) - rtPos * std::sin(arg);
    const double k13 = std::cos(arg) + rtNeg * std::sin(arg), k14 = std::cos(arg) - rtNeg * std::sin(arg);
    c.a11 = common * k11;
    c.a12 = common * k12;
    c.a13 = common * k13;
    c.a14 = common * k14;
    const C g = std::exp(C(-B * T, arg));
    const C last = T * std::exp(B * T) / (-1 / std::exp(B * T) + 1.0 + vec * (1 - std::exp(B * T)));
    c.gain = std::abs((vec - g * k11) * (vec - g * k12) * (vec - g * k13) * (vec - g * k14) * std::pow(last, 4));
    return c;
}

/// scipy.signal.lfilter([b0 b1 b2], [1 a1 a2], x), zero initial state,
/// transposed direct form II.
void lfilter(double b0, double b1, double b2, double a1, double a2, std::vector<double> &x)
{
    double z0 = 0, z1 = 0;
    for (double &v : x) {
        const double in = v;
        const double y = b0 * in + z0;
        z0 = b1 * in - a1 * y + z1;
        z1 = b2 * in - a2 * y;
        v = y;
    }
}

} // namespace

std::vector<std::vector<double>> gtgram(const std::vector<double> &wave, double fs, double windowTime, double hopTime,
                                        unsigned channels, double fMin)
{
    const auto cfs = centreFreqs(fs, channels, fMin);
    // gtgram_xe flips the coefficient rows: row r uses cfs[channels-1-r].
    const std::size_t n = wave.size();
    const int nwin = static_cast<int>(roundHalfAway(windowTime * fs));
    const int hop = static_cast<int>(roundHalfAway(hopTime * fs));
    if (nwin <= 0 || hop <= 0 || static_cast<int>(n) < nwin)
        throw std::invalid_argument("clip shorter than one gammatone window");
    const int cols = 1 + static_cast<int>(std::floor(double(static_cast<int>(n) - nwin) / hop));
    std::vector<std::vector<double>> y(channels, std::vector<double>(cols));
    std::vector<double> x;
    for (unsigned r = 0; r < channels; ++r) {
        const Coefs c = makeErbFilter(fs, cfs[channels - 1 - r]);
        x = wave;
        lfilter(c.a0, c.a11, c.a2, c.b1, c.b2, x);
        lfilter(c.a0, c.a12, c.a2, c.b1, c.b2, x);
        lfilter(c.a0, c.a13, c.a2, c.b1, c.b2, x);
        lfilter(c.a0, c.a14, c.a2, c.b1, c.b2, x);
        for (double &v : x) {
            v /= c.gain;
            v *= v; // xe = xf²
        }
        for (int col = 0; col < cols; ++col) {
            double sum = 0;
            const std::size_t start = static_cast<std::size_t>(col) * hop;
            for (int k = 0; k < nwin; ++k)
                sum += x[start + k];
            y[r][col] = std::sqrt(sum / nwin);
        }
    }
    return y;
}

std::vector<float> extract(const std::vector<int16_t> &pcm, const FeatureSpec &spec)
{
    // The raw int16 values, not scaled to ±1: db_min/db_max depend on it.
    std::vector<double> wave(pcm.begin(), pcm.end());
    const auto g = gtgram(wave, spec.sampleRate, spec.windowTime, spec.hopTime, spec.bands, spec.fMin);
    const std::size_t rows = g.size(), cols = rows ? g[0].size() : 0;
    std::vector<float> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const auto &src = g[rows - 1 - r]; // flipud
        for (std::size_t c = 0; c < cols; ++c) {
            const double db = 20.0 * std::log10(src[c] + 1e-9);
            const double v = (db - spec.dbMin) / (spec.dbMax - spec.dbMin);
            out[r * cols + c] = static_cast<float>(std::clamp(v, 0.0, 1.0));
        }
    }
    return out;
}

} // namespace esca::aiserver
