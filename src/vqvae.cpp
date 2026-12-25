#include "vqvae.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace esca::aiserver {

namespace {

struct Reader {
    const uint8_t *p, *end;
    bool done() const { return p >= end; }
    uint64_t varint()
    {
        uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (p >= end)
                throw std::runtime_error("truncated ONNX file");
            const uint8_t b = *p++;
            v |= uint64_t(b & 0x7F) << shift;
            if (!(b & 0x80))
                return v;
        }
        throw std::runtime_error("bad varint in ONNX file");
    }
    /// Field number and wire type of the next key.
    std::pair<uint32_t, uint32_t> key()
    {
        const uint64_t k = varint();
        return { uint32_t(k >> 3), uint32_t(k & 7) };
    }
    Reader bytes()
    {
        const uint64_t n = varint();
        if (uint64_t(end - p) < n)
            throw std::runtime_error("truncated ONNX field");
        Reader r { p, p + n };
        p += n;
        return r;
    }
    void skip(uint32_t wire)
    {
        switch (wire) {
        case 0: varint(); break;
        case 1: p += 8; break;
        case 2: bytes(); break;
        case 5: p += 4; break;
        default: throw std::runtime_error("unsupported protobuf wire type");
        }
    }
    std::string str()
    {
        const Reader r = bytes();
        return std::string(reinterpret_cast<const char *>(r.p), r.end - r.p);
    }
};

void readTensor(Reader r, std::string &name, Tensor &t, bool &isFloat)
{
    int32_t type = 0;
    std::vector<float> floatData;
    std::string raw;
    while (!r.done()) {
        const auto [field, wire] = r.key();
        if (field == 1 && wire == 0) {
            t.dims.push_back(static_cast<int64_t>(r.varint()));
        } else if (field == 1 && wire == 2) {
            Reader packed = r.bytes();
            while (!packed.done())
                t.dims.push_back(static_cast<int64_t>(packed.varint()));
        } else if (field == 2 && wire == 0) {
            type = static_cast<int32_t>(r.varint());
        } else if (field == 4 && wire == 2) {
            Reader packed = r.bytes();
            while (packed.p + 4 <= packed.end) {
                float f;
                std::memcpy(&f, packed.p, 4);
                floatData.push_back(f);
                packed.p += 4;
            }
        } else if (field == 8 && wire == 2) {
            name = r.str();
        } else if (field == 9 && wire == 2) {
            raw = r.str();
        } else {
            r.skip(wire);
        }
    }
    isFloat = type == 1;
    if (!isFloat)
        return;
    if (!raw.empty()) {
        t.data.resize(raw.size() / 4);
        std::memcpy(t.data.data(), raw.data(), t.data.size() * 4); // little-endian, as the board is
    } else {
        t.data = std::move(floatData);
    }
}

std::size_t count(const Tensor &t)
{
    std::size_t n = 1;
    for (auto d : t.dims)
        n *= static_cast<std::size_t>(d);
    return n;
}

const Tensor &need(const OnnxGraph &g, const std::string &name, std::vector<int64_t> dims)
{
    const auto it = g.weights.find(name);
    if (it == g.weights.end())
        throw std::runtime_error("model has no weight " + name);
    if (it->second.dims != dims || it->second.data.size() != count(it->second))
        throw std::runtime_error("weight " + name + " has an unexpected shape");
    return it->second;
}

/// 3×3, stride 1, padding 1 on C×32×32. For a transposed convolution the
/// weight is (Cin, Cout, 3, 3) and the kernel is used flipped.
std::vector<float> conv3(const std::vector<float> &x, std::size_t cin, const Tensor &w, const Tensor &b, bool transposed)
{
    const std::size_t H = 32, W = 32;
    const std::size_t cout = transposed ? std::size_t(w.dims[1]) : std::size_t(w.dims[0]);
    std::vector<float> y(cout * H * W);
    for (std::size_t co = 0; co < cout; ++co) {
        float *out = &y[co * H * W];
        for (std::size_t i = 0; i < H * W; ++i)
            out[i] = b.data[co];
        for (std::size_t ci = 0; ci < cin; ++ci) {
            const float *in = &x[ci * H * W];
            for (int kh = 0; kh < 3; ++kh)
                for (int kw = 0; kw < 3; ++kw) {
                    // conv: y[i][j] += x[i+kh-1][j+kw-1]·w[co][ci][kh][kw]
                    // convT: y[i][j] += x[i+1-kh][j+1-kw]·w[ci][co][kh][kw]
                    const float k = transposed ? w.data[((ci * cout + co) * 3 + kh) * 3 + kw]
                                               : w.data[((co * cin + ci) * 3 + kh) * 3 + kw];
                    const int di = transposed ? 1 - kh : kh - 1, dj = transposed ? 1 - kw : kw - 1;
                    for (int i = 0; i < int(H); ++i) {
                        const int si = i + di;
                        if (si < 0 || si >= int(H))
                            continue;
                        for (int j = 0; j < int(W); ++j) {
                            const int sj = j + dj;
                            if (sj >= 0 && sj < int(W))
                                out[i * W + j] += in[si * W + sj] * k;
                        }
                    }
                }
        }
    }
    return y;
}

} // namespace

OnnxGraph readOnnx(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string buf = ss.str();
    Reader model { reinterpret_cast<const uint8_t *>(buf.data()), reinterpret_cast<const uint8_t *>(buf.data()) + buf.size() };
    OnnxGraph g;
    bool sawGraph = false;
    while (!model.done()) {
        const auto [field, wire] = model.key();
        if (field != 7 || wire != 2) {
            model.skip(wire);
            continue;
        }
        sawGraph = true;
        Reader graph = model.bytes();
        while (!graph.done()) {
            const auto [gf, gw] = graph.key();
            if (gf == 1 && gw == 2) { // NodeProto
                Reader node = graph.bytes();
                OnnxGraph::Node n;
                while (!node.done()) {
                    const auto [nf, nw] = node.key();
                    if (nf == 1 && nw == 2)
                        n.inputs.push_back(node.str());
                    else if (nf == 4 && nw == 2)
                        n.op = node.str();
                    else
                        node.skip(nw);
                }
                g.nodes.push_back(std::move(n));
            } else if (gf == 5 && gw == 2) { // TensorProto initializer
                std::string name;
                Tensor t;
                bool isFloat = false;
                readTensor(graph.bytes(), name, t, isFloat);
                if (isFloat)
                    g.weights[name] = std::move(t);
            } else {
                graph.skip(gw);
            }
        }
    }
    if (!sawGraph)
        throw std::runtime_error(path + " is not an ONNX model");
    return g;
}

VqVae::VqVae(const std::string &onnxPath)
{
    const OnnxGraph g = readOnnx(onnxPath);
    std::vector<const OnnxGraph::Node *> convs, convTs, matmuls, adds;
    for (const auto &n : g.nodes) {
        if (n.op == "Conv") convs.push_back(&n);
        else if (n.op == "ConvTranspose") convTs.push_back(&n);
        else if (n.op == "MatMul") matmuls.push_back(&n);
        else if (n.op == "Add") adds.push_back(&n);
    }
    if (convs.size() != 3 || convTs.size() != 3 || matmuls.size() != 2 || adds.size() < 1)
        throw std::runtime_error("not the expected VQ-VAE: wrong layers");
    const std::vector<std::vector<int64_t>> encW { { 32, 1, 3, 3 }, { 64, 32, 3, 3 }, { 64, 64, 3, 3 } };
    const std::vector<std::vector<int64_t>> decW { { 64, 64, 3, 3 }, { 64, 32, 3, 3 }, { 32, 1, 3, 3 } };
    for (int i = 0; i < 3; ++i) {
        encoder_.push_back({ need(g, convs[i]->inputs.at(1), encW[i]), need(g, convs[i]->inputs.at(2), { encW[i][0] }), false });
        decoder_.push_back({ need(g, convTs[i]->inputs.at(1), decW[i]), need(g, convTs[i]->inputs.at(2), { decW[i][1] }), true });
    }
    embT_ = need(g, matmuls[0]->inputs.at(1), { 64, 128 });
    codebook_ = need(g, matmuls[1]->inputs.at(1), { 128, 64 });
    embSq_ = need(g, adds[0]->inputs.at(1), { 128 });
}

std::vector<float> VqVae::reconstruct(const std::vector<float> &image) const
{
    if (image.size() != 32 * 32)
        throw std::invalid_argument("the model takes a 32x32 image");
    std::vector<float> z = image;
    std::size_t c = 1;
    for (const auto &l : encoder_) {
        z = conv3(z, c, l.w, l.b, false);
        c = std::size_t(l.w.dims[0]);
        for (float &v : z)
            v = std::max(v, 0.0f);
    }
    // Quantise each of the 32×32 positions to its nearest code, computed as
    // the graph does: |z|² + |e|² − 2 z·e, first minimum wins.
    const std::size_t P = 32 * 32, D = 64, K = 128;
    std::vector<float> q(D * P);
    std::vector<float> zp(D);
    for (std::size_t p = 0; p < P; ++p) {
        float zz = 0;
        for (std::size_t d = 0; d < D; ++d) {
            zp[d] = z[d * P + p];
            zz += zp[d] * zp[d];
        }
        std::size_t best = 0;
        float bestDist = std::numeric_limits<float>::infinity();
        for (std::size_t k = 0; k < K; ++k) {
            float dot = 0;
            for (std::size_t d = 0; d < D; ++d)
                dot += zp[d] * embT_.data[d * K + k];
            const float dist = (zz + embSq_.data[k]) - 2.0f * dot;
            if (dist < bestDist) {
                bestDist = dist;
                best = k;
            }
        }
        for (std::size_t d = 0; d < D; ++d) {
            const float e = codebook_.data[best * D + d];
            q[d * P + p] = z[d * P + p] + (e - z[d * P + p]); // the straight-through add of the graph
        }
    }
    std::vector<float> y = q;
    c = D;
    for (std::size_t i = 0; i < decoder_.size(); ++i) {
        y = conv3(y, c, decoder_[i].w, decoder_[i].b, true);
        c = std::size_t(decoder_[i].w.dims[1]);
        for (float &v : y)
            v = i + 1 < decoder_.size() ? std::max(v, 0.0f) : 1.0f / (1.0f + std::exp(-v));
    }
    return y;
}

double VqVae::score(const std::vector<float> &image) const
{
    const auto y = reconstruct(image);
    double sum = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double d = double(image[i]) - double(y[i]);
        sum += d * d;
    }
    return sum / double(y.size());
}

} // namespace esca::aiserver
