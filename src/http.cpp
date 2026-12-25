#include "http.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

namespace esca::aiserver::http {

std::optional<std::string> Request::header(const std::string &name) const
{
    const auto it = headers.find(name);
    if (it == headers.end())
        return std::nullopt;
    return it->second;
}

Response Response::json(int status, const std::string &body)
{
    Response r;
    r.status = status;
    r.body = body;
    return r;
}

Response Response::error(int status, const std::string &detail)
{
    return json(status, nlohmann::json({ { "detail", detail } }).dump());
}

namespace {
const char *reason(int s)
{
    switch (s) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    }
    return "Unknown";
}

std::string lower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}
} // namespace

bool parseRequest(std::string &buf, Request &out, std::size_t maxBody)
{
    const auto end = buf.find("\r\n\r\n");
    if (end == std::string::npos) {
        if (buf.size() > 64 * 1024)
            throw std::runtime_error("request head too large");
        return false;
    }
    Request r;
    const auto lineEnd = buf.find("\r\n");
    const std::string line = buf.substr(0, lineEnd);
    const auto s1 = line.find(' '), s2 = line.rfind(' ');
    if (s1 == std::string::npos || s2 == s1 || line.compare(s2 + 1, 5, "HTTP/") != 0)
        throw std::runtime_error("bad request line");
    r.method = line.substr(0, s1);
    std::string target = line.substr(s1 + 1, s2 - s1 - 1);
    if (const auto q = target.find('?'); q != std::string::npos) {
        r.query = target.substr(q + 1);
        target.resize(q);
    }
    r.path = target;
    std::size_t at = lineEnd + 2;
    while (at < end) {
        const auto e = buf.find("\r\n", at);
        const std::string h = buf.substr(at, e - at);
        const auto c = h.find(':');
        if (c != std::string::npos) {
            std::string v = h.substr(c + 1);
            v.erase(0, v.find_first_not_of(" \t"));
            r.headers[lower(h.substr(0, c))] = v;
        }
        at = e + 2;
    }
    const std::size_t bodyAt = end + 4;
    std::size_t consumed;
    if (r.headers.count("transfer-encoding") && lower(r.headers["transfer-encoding"]).find("chunked") != std::string::npos) {
        std::size_t p = bodyAt;
        std::string body;
        for (;;) {
            const auto e = buf.find("\r\n", p);
            if (e == std::string::npos)
                return false;
            const std::size_t n = std::stoul(buf.substr(p, e - p), nullptr, 16);
            p = e + 2;
            if (n == 0) {
                if (buf.size() < p + 2)
                    return false;
                consumed = p + 2;
                break;
            }
            if (body.size() + n > maxBody)
                throw std::length_error("request body too large");
            if (buf.size() < p + n + 2)
                return false;
            body.append(buf, p, n);
            p += n + 2;
        }
        r.body = std::move(body);
    } else {
        const std::size_t n = r.headers.count("content-length") ? std::stoul(r.headers["content-length"]) : 0;
        if (n > maxBody)
            throw std::length_error("request body too large");
        if (buf.size() < bodyAt + n)
            return false;
        r.body = buf.substr(bodyAt, n);
        consumed = bodyAt + n;
    }
    buf.erase(0, consumed);
    out = std::move(r);
    return true;
}

std::string formatResponse(const Response &r, bool keepAlive)
{
    return "HTTP/1.1 " + std::to_string(r.status) + " " + reason(r.status) + "\r\nContent-Type: " + r.contentType +
           "\r\nContent-Length: " + std::to_string(r.body.size()) + "\r\nConnection: " + (keepAlive ? "keep-alive" : "close") +
           "\r\n\r\n" + r.body;
}

std::map<std::string, Part> parseMultipart(const std::string &body, const std::string &contentType)
{
    std::map<std::string, Part> parts;
    const auto b = contentType.find("boundary=");
    if (b == std::string::npos)
        throw std::runtime_error("multipart without a boundary");
    std::string boundary = contentType.substr(b + 9);
    if (const auto semi = boundary.find(';'); semi != std::string::npos)
        boundary.resize(semi);
    if (!boundary.empty() && boundary.front() == '"')
        boundary = boundary.substr(1, boundary.size() - 2);
    const std::string delim = "--" + boundary;
    std::size_t at = body.find(delim);
    while (at != std::string::npos) {
        at += delim.size();
        if (body.compare(at, 2, "--") == 0)
            break;
        at += 2; // CRLF
        const auto headEnd = body.find("\r\n\r\n", at);
        if (headEnd == std::string::npos)
            break;
        const std::string head = body.substr(at, headEnd - at);
        const auto next = body.find("\r\n" + delim, headEnd + 4);
        if (next == std::string::npos)
            break;
        std::string name, filename;
        auto param = [&](const std::string &key) -> std::string {
            const auto k = head.find(key + "=\"");
            if (k == std::string::npos)
                return {};
            const auto s = k + key.size() + 2;
            return head.substr(s, head.find('"', s) - s);
        };
        name = param("name");
        filename = param("filename");
        if (!name.empty())
            parts[name] = { filename, body.substr(headEnd + 4, next - headEnd - 4) };
        at = next + 2;
    }
    return parts;
}

struct Server::Queue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::pair<int, std::string>> q;
};

Server::Server(const std::string &listen, Handler handler, unsigned threads, std::size_t maxBody)
    : handler_(std::move(handler)), maxBody_(maxBody), queue_(std::make_unique<Queue>())
{
    const auto colon = listen.rfind(':');
    const std::string host = colon == std::string::npos ? "127.0.0.1" : listen.substr(0, colon);
    const uint16_t port = static_cast<uint16_t>(std::stoul(colon == std::string::npos ? listen : listen.substr(colon + 1)));
    sockaddr_in a {};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1)
        throw std::runtime_error("not an IPv4 address: " + host);
    fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    const int one = 1;
    setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (::bind(fd_, reinterpret_cast<sockaddr *>(&a), sizeof a) < 0 || ::listen(fd_, 16) < 0) {
        const std::string e = std::strerror(errno);
        ::close(fd_);
        throw std::runtime_error("cannot listen on " + listen + ": " + e);
    }
    socklen_t len = sizeof a;
    getsockname(fd_, reinterpret_cast<sockaddr *>(&a), &len);
    port_ = ntohs(a.sin_port);
    if (pipe2(wake_, O_CLOEXEC | O_NONBLOCK) < 0)
        throw std::runtime_error("pipe");
    for (unsigned i = 0; i < threads; ++i)
        workers_.emplace_back([this] {
            for (;;) {
                std::pair<int, std::string> c;
                {
                    std::unique_lock<std::mutex> l(queue_->m);
                    queue_->cv.wait(l, [this] { return stop_ || !queue_->q.empty(); });
                    if (stop_ && queue_->q.empty())
                        return;
                    c = queue_->q.front();
                    queue_->q.pop_front();
                }
                serve(c.first, c.second);
            }
        });
    acceptor_ = std::thread([this] { acceptLoop(); });
}

Server::~Server()
{
    stop_ = true;
    (void)!::write(wake_[1], "x", 1);
    acceptor_.join();
    queue_->cv.notify_all();
    for (auto &w : workers_)
        w.join();
    ::close(fd_);
    ::close(wake_[0]);
    ::close(wake_[1]);
}

void Server::acceptLoop()
{
    while (!stop_) {
        pollfd p[2] = { { fd_, POLLIN, 0 }, { wake_[0], POLLIN, 0 } };
        if (::poll(p, 2, 1000) <= 0 || !(p[0].revents & POLLIN))
            continue;
        sockaddr_in a {};
        socklen_t len = sizeof a;
        const int c = ::accept4(fd_, reinterpret_cast<sockaddr *>(&a), &len, SOCK_CLOEXEC);
        if (c < 0)
            continue;
        const int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        char b[INET_ADDRSTRLEN] = "?";
        inet_ntop(AF_INET, &a.sin_addr, b, sizeof b);
        {
            std::lock_guard<std::mutex> l(queue_->m);
            queue_->q.emplace_back(c, b);
        }
        queue_->cv.notify_one();
    }
}

void Server::serve(int fd, const std::string &peer)
{
    std::string buf;
    for (;;) {
        Request req;
        bool have = false;
        try {
            while (!(have = parseRequest(buf, req, maxBody_))) {
                pollfd p { fd, POLLIN, 0 };
                if (::poll(&p, 1, 5000) <= 0 || stop_) // idle keep-alive connections close after 5 s
                    break;
                char tmp[65536];
                const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
                if (n <= 0)
                    break;
                buf.append(tmp, static_cast<std::size_t>(n));
            }
        } catch (const std::length_error &e) {
            const std::string out = formatResponse(Response::error(413, e.what()), false);
            (void)!::send(fd, out.data(), out.size(), MSG_NOSIGNAL);
            break;
        } catch (const std::exception &e) {
            const std::string out = formatResponse(Response::error(400, e.what()), false);
            (void)!::send(fd, out.data(), out.size(), MSG_NOSIGNAL);
            break;
        }
        if (!have)
            break;
        req.peer = peer;
        Response res;
        try {
            res = handler_(req);
        } catch (const std::exception &e) {
            // One request failing (a model crashing inside) is that request's
            // problem, not the server's (QA02).
            res = Response::error(500, e.what());
        }
        const bool keep = lower(req.header("connection").value_or("keep-alive")) != "close";
        const std::string out = formatResponse(res, keep);
        if (::send(fd, out.data(), out.size(), MSG_NOSIGNAL) != static_cast<ssize_t>(out.size()) || !keep)
            break;
    }
    ::close(fd);
}

} // namespace esca::aiserver::http
