// The HTTP front (SDD-43 HttpFront): HTTP/1.1 with keep-alive, a pool of
// worker threads, a cap on the request size, Content-Length bodies (and
// chunked ones, which curl does not send but a script might). Written here
// because the board needs this much and no more.

#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace esca::aiserver::http {

struct Request {
    std::string method, path, query;
    std::map<std::string, std::string> headers; ///< lower-case names
    std::string body;
    std::string peer; ///< client address
    std::optional<std::string> header(const std::string &name) const;
};

struct Response {
    int status = 200;
    std::string contentType = "application/json";
    std::string body;
    static Response json(int status, const std::string &body);
    static Response error(int status, const std::string &detail); ///< {"detail": ...} like FastAPI
};

/// Parses one request from the front of `buf`; false when it is incomplete.
/// Throws std::runtime_error (→ 400) on a malformed one, std::length_error
/// (→ 413) when it is over `maxBody`.
bool parseRequest(std::string &buf, Request &out, std::size_t maxBody);
std::string formatResponse(const Response &r, bool keepAlive);

/// Parts of a multipart/form-data body: name → (filename, content).
struct Part {
    std::string filename, content;
};
std::map<std::string, Part> parseMultipart(const std::string &body, const std::string &contentType);

class Server {
public:
    using Handler = std::function<Response(const Request &)>;
    /// Listens on "host:port" (IPv4).
    Server(const std::string &listen, Handler handler, unsigned threads = 4, std::size_t maxBody = 10u << 20);
    ~Server();
    uint16_t port() const { return port_; }

private:
    void acceptLoop();
    void serve(int fd, const std::string &peer);
    Handler handler_;
    std::size_t maxBody_;
    int fd_ = -1;
    int wake_[2] = { -1, -1 };
    uint16_t port_ = 0;
    std::atomic<bool> stop_ { false };
    std::vector<std::thread> workers_;
    std::thread acceptor_;
    // A tiny queue of accepted connections for the workers.
    struct Queue;
    std::unique_ptr<Queue> queue_;
};

} // namespace esca::aiserver::http
