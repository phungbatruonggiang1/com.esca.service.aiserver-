// The anomaly model (SDD-43 AnomalyModel). The VQ-VAE is small enough to
// run on the CPU at one clip every two seconds, so the board needs no ONNX
// runtime for it: the weights are read straight from vqvae32.onnx and the
// network (3 convolutions, nearest-codebook quantisation, 3 transposed
// convolutions and a sigmoid) is computed here, in float32 as the graph does.
// The file's structure is checked against what this code computes; a model
// with another structure is refused rather than misread.
//
// Score: mean squared error between the input image and the output, the
// output taken in its NHWC layout (TC03); with one channel that is the same
// 32×32 grid.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace esca::aiserver {

struct Tensor {
    std::vector<int64_t> dims;
    std::vector<float> data;
};

/// The initializers of an ONNX file (float32 only) and its nodes in order.
struct OnnxGraph {
    struct Node {
        std::string op;
        std::vector<std::string> inputs;
    };
    std::map<std::string, Tensor> weights;
    std::vector<Node> nodes;
};

/// A minimal protobuf reader for ONNX ModelProto: enough for initializers
/// and node inputs. Throws std::runtime_error on a malformed file.
OnnxGraph readOnnx(const std::string &path);

class VqVae {
public:
    /// Throws std::runtime_error when the file is not this network.
    explicit VqVae(const std::string &onnxPath);
    /// Reconstruction of a 32×32 image (row-major), values 0..1.
    std::vector<float> reconstruct(const std::vector<float> &image) const;
    /// The score the threshold is calibrated against.
    double score(const std::vector<float> &image) const;

private:
    struct Layer {
        Tensor w, b;
        bool transposed;
    };
    std::vector<Layer> encoder_, decoder_;
    Tensor embT_;     ///< (64, 128): z · embT gives the dot products
    Tensor embSq_;    ///< (128,): squared norms of the codes
    Tensor codebook_; ///< (128, 64)
};

} // namespace esca::aiserver
