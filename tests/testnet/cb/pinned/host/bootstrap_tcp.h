#pragma once

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <limits>

namespace bootstrap_tcp {

using Clock = std::chrono::steady_clock;

class Socket {
 public:
  Socket() = default;
  explicit Socket(int fd) : fd_(fd) {}
  ~Socket() { reset(); }
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;

  int get() const { return fd_; }
  int take() { const int fd = fd_; fd_ = -1; return fd; }
  void reset(int next = -1) {
    if (fd_ >= 0) close(fd_);
    fd_ = next;
  }

 private:
  int fd_ = -1;
};

inline bool same_peer(const sockaddr_in& a, const sockaddr_in& b) {
  return a.sin_family == AF_INET && b.sin_family == AF_INET &&
         a.sin_addr.s_addr == b.sin_addr.s_addr && a.sin_port == b.sin_port;
}

inline int wait_ready(int fd, short events, Clock::time_point deadline) {
  while (Clock::now() < deadline) {
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (left <= 0) return ETIMEDOUT;
    pollfd watch{fd, events, 0};
    const int rc = poll(&watch, 1, left > INT32_MAX ? INT32_MAX : int(left));
    if (rc > 0) return 0;
    if (rc < 0 && errno != EINTR) return errno;
  }
  return ETIMEDOUT;
}

inline int open_sender(Socket& channel, const sockaddr_in& source, const sockaddr_in& peer,
                       Clock::time_point deadline, bool nodelay = false) {
  channel.reset(socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
  const int fd = channel.get();
  if (fd < 0 || bind(fd, reinterpret_cast<const sockaddr*>(&source), sizeof(source))) return errno;
  const int one = 1;
  if (nodelay && setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one))) return errno;
  if (!connect(fd, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer))) return 0;
  if (errno != EINPROGRESS) return errno;
  if (int error = wait_ready(fd, POLLOUT, deadline)) return error;
  int error = 0;
  socklen_t length = sizeof(error);
  return getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length) ? errno : error;
}

inline int send_frame(int fd, const uint8_t* frame, size_t size, Clock::time_point deadline) {
  if (!size || size > UINT16_MAX) return EMSGSIZE;
  const uint8_t header[] = {uint8_t(size >> 8), uint8_t(size)};
  const uint8_t* bytes[] = {header, frame};
  size_t left[] = {sizeof(header), size};
  for (unsigned part = 0; part < 2; ++part) {
    while (left[part]) {
      if (Clock::now() >= deadline) return ETIMEDOUT;
      const int flags = MSG_NOSIGNAL | MSG_DONTWAIT | (part == 0 ? MSG_MORE : 0);
      const ssize_t n = send(fd, bytes[part], left[part], flags);
      if (n > 0) { bytes[part] += n; left[part] -= size_t(n); continue; }
      if (!n) return EPIPE;
      if (errno == EINTR) continue;
      if (errno != EAGAIN && errno != EWOULDBLOCK) return errno;
      if (int error = wait_ready(fd, POLLOUT, deadline)) return error;
    }
  }
  return 0;
}

struct Sends {
  uint64_t calls{}, partial_writes{}, blocked{}, blocked_ns{}, bytes{};
};

// Send complete length-prefixed frames as one paced group. Partial writes
// advance only across already accepted bytes, so no frame is sent again.
template<size_t Max, class Frame>
int send_frames(int fd, size_t count, Frame get, Clock::time_point deadline, Sends& stats) {
  if (!count || count > Max) return EINVAL;
  std::array<std::array<uint8_t, 2>, Max> headers{};
  std::array<iovec, 2 * Max> pieces{};
  size_t remaining = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto& frame = get(i);
    const size_t size = frame.size();
    if (!size || size > UINT16_MAX) return EMSGSIZE;
    headers[i] = {uint8_t(size >> 8), uint8_t(size)};
    pieces[2 * i] = {headers[i].data(), 2};
    pieces[2 * i + 1] = {const_cast<uint8_t*>(frame.data()), size};
    remaining += 2 + size;
  }

  size_t first = 0;
  while (remaining) {
    if (Clock::now() >= deadline) return ETIMEDOUT;
    msghdr message{};
    message.msg_iov = pieces.data() + first;
    message.msg_iovlen = 2 * count - first;
    const ssize_t sent = sendmsg(fd, &message, MSG_NOSIGNAL | MSG_DONTWAIT);
    ++stats.calls;
    if (sent > 0) {
      size_t consumed = size_t(sent);
      stats.bytes += consumed;
      remaining -= consumed;
      stats.partial_writes += remaining != 0;
      while (first < 2 * count && consumed >= pieces[first].iov_len)
        consumed -= pieces[first++].iov_len;
      if (consumed) {
        auto& part = pieces[first];
        part.iov_base = static_cast<uint8_t*>(part.iov_base) + consumed;
        part.iov_len -= consumed;
      }
      continue;
    }
    if (!sent) return EPIPE;
    if (errno == EINTR) continue;
    if (errno != EAGAIN && errno != EWOULDBLOCK) return errno;
    ++stats.blocked;
    const auto started = Clock::now();
    const int error = wait_ready(fd, POLLOUT, deadline);
    stats.blocked_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
    if (error) return error;
  }
  return 0;
}

inline int finish_sender(int fd, Clock::time_point deadline) {
  if (shutdown(fd, SHUT_WR)) return errno;
  for (;;) {
    if (int error = wait_ready(fd, POLLIN, deadline)) return error;
    uint8_t extra;
    const ssize_t n = recv(fd, &extra, sizeof(extra), MSG_DONTWAIT);
    if (!n) return 0;
    if (n > 0) return EPROTO;
    if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return errno;
  }
}

template<class Tcp, class Udp>
bool poll_both(bool& tcp_first, Tcp tcp, Udp udp) {
  const bool first = tcp_first ? tcp() : udp();
  const bool second = tcp_first ? udp() : tcp();
  if (first || second) tcp_first = !tcp_first;
  return first || second;
}

// A single configured epoch. A dropped connection can strand an already
// delivered prefix, so only a full fresh application run can start a new one.
template<size_t FrameMax>
class Receiver {
 public:
  static_assert(FrameMax > 0 && FrameMax <= UINT16_MAX);

  int listen_at(const sockaddr_in& address, const sockaddr_in& peer) {
    if (started_ || peer.sin_family != AF_INET || !peer.sin_port ||
        peer.sin_addr.s_addr == htonl(INADDR_ANY)) return EINVAL;
    listener_.reset(socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    if (listener_.get() < 0) return errno;
    if (bind(listener_.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) ||
        listen(listener_.get(), 1)) {
      const int error = errno;
      listener_.reset();
      return error;
    }
    expected_ = peer;
    started_ = active_ = true;
    return 0;
  }

  bool active() const { return active_; }
  int error() const { return error_; }

  template<class Submit>
  unsigned drain(unsigned budget, Submit submit) {
    if (!budget || !active_) return 0;
    if (connection_.get() < 0) {
      sockaddr_in peer{};
      socklen_t length = sizeof(peer);
      Socket accepted(accept4(listener_.get(), reinterpret_cast<sockaddr*>(&peer), &length,
                               SOCK_CLOEXEC | SOCK_NONBLOCK));
      if (accepted.get() < 0) {
        if (!temporary(errno)) finish(errno);
        return 0;
      }
      if (length != sizeof(peer) || !same_peer(peer, expected_)) return 0;
      // Transfer the accepted descriptor and end the listen epoch before
      // producing any input. The endpoint never accepts a replacement stream.
      connection_.reset(accepted.take());
      listener_.reset();
    }
    unsigned complete = 0;
    while (complete < budget) {
      uint8_t* target = length_ ? frame_.data() : header_.data();
      const size_t need = length_ ? length_ : header_.size();
      const ssize_t got = recv(connection_.get(), target + offset_, need - offset_, MSG_DONTWAIT);
      if (got <= 0) {
        if (!got) finish(offset_ || length_ ? EPROTO : 0);
        else if (!temporary(errno)) finish(errno);
        break;
      }
      offset_ += size_t(got);
      if (offset_ != need) continue;
      offset_ = 0;
      if (!length_) {
        length_ = uint16_t(header_[0] << 8 | header_[1]);
        if (!length_ || length_ > FrameMax) { finish(EMSGSIZE); break; }
        continue;
      }
      submit(frame_.data(), length_, expected_);
      length_ = 0;
      ++complete;
    }
    return complete;
  }

 private:
  static bool temporary(int error) { return error == EAGAIN || error == EWOULDBLOCK || error == EINTR; }
  void finish(int error) {
    error_ = error;
    active_ = false;
    listener_.reset();
    connection_.reset();
  }

  Socket listener_, connection_;
  sockaddr_in expected_{};
  std::array<uint8_t, 2> header_{};
  std::array<uint8_t, FrameMax> frame_{};
  size_t offset_ = 0;
  uint16_t length_ = 0;
  bool started_ = false, active_ = false;
  int error_ = 0;
};

}  // namespace bootstrap_tcp
