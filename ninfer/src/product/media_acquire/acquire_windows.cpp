// Windows implementation of product/media_acquire: file, bytes, base64 data URI and WinHTTP fetch.
// The POSIX unit (acquire.cpp) relies on libcurl and BSD sockets, neither of which is available in
// this build environment, so the same public contract is provided here instead.

#include "product/media_acquire/acquire.h"

#include <windows.h>
#include <winhttp.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::product::media_acquire {
namespace {

void check_control(const Policy& policy) {
    if (policy.is_cancelled && policy.is_cancelled()) { throw Error(ErrorKind::Cancelled, "media request cancelled"); }
    if (policy.deadline != std::chrono::steady_clock::time_point{} &&
        std::chrono::steady_clock::now() >= policy.deadline) {
        throw Error(ErrorKind::DeadlineExceeded, "media deadline exceeded");
    }
}

std::vector<std::uint8_t> decode_base64(std::string_view text) {
    static constexpr std::array<std::int8_t, 256> table = [] {
        std::array<std::int8_t, 256> out{};
        out.fill(-1);
        const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int index = 0; index < 64; ++index) { out[static_cast<unsigned char>(alphabet[index])] = static_cast<std::int8_t>(index); }
        return out;
    }();
    std::vector<std::uint8_t> out;
    out.reserve(text.size() / 4 * 3 + 3);
    std::uint32_t bits = 0;
    int count = 0;
    bool padded = false;
    for (char c : text) {
        if (c == '\n' || c == '\r' || c == ' ' || c == '\t') { continue; }
        if (c == '=') { padded = true; continue; }
        if (padded || table[static_cast<unsigned char>(c)] < 0) { throw std::invalid_argument("malformed base64 media data"); }
        bits = (bits << 6U) | static_cast<std::uint32_t>(table[static_cast<unsigned char>(c)]);
        count += 6;
        if (count >= 8) {
            count -= 8;
            out.push_back(static_cast<std::uint8_t>((bits >> static_cast<unsigned>(count)) & 0xFFU));
        }
    }
    if (count >= 6) { throw std::invalid_argument("malformed base64 media padding"); }
    return out;
}

std::vector<std::uint8_t> read_path(const std::string& value, const Policy& policy) {
    std::filesystem::path path(value);
    if (!policy.media_root.empty()) {
        std::error_code ec;
        const auto root = std::filesystem::weakly_canonical(policy.media_root, ec);
        const auto full = std::filesystem::weakly_canonical(path, ec);
        if (!ec && !root.empty() && full.string().rfind(root.string(), 0) != 0) {
            throw std::invalid_argument("media path escapes the configured media root");
        }
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::invalid_argument("failed to open media path: " + path.string()); }
    stream.seekg(0, std::ios::end);
    const std::streamoff end = stream.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > policy.max_bytes) {
        throw Error(ErrorKind::BudgetExceeded, "media file exceeds byte limit");
    }
    stream.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    if (!bytes.empty()) {
        stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!stream) { throw std::invalid_argument("failed to read media path: " + path.string()); }
    }
    check_control(policy);
    return bytes;
}

std::wstring widen(const std::string& text) {
    if (text.empty()) { return {}; }
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring out(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size);
    return out;
}

std::vector<std::uint8_t> fetch_url(const std::string& url, const Policy& policy) {
    if (!policy.allow_remote) { throw Error(ErrorKind::RemoteUnavailable, "remote media is disabled"); }
    const std::wstring wide_url = widen(url);
    URL_COMPONENTS parts{};
    parts.dwStructSize = sizeof(parts);
    parts.dwSchemeLength = static_cast<DWORD>(-1);
    parts.dwHostNameLength = static_cast<DWORD>(-1);
    parts.dwUrlPathLength = static_cast<DWORD>(-1);
    parts.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(wide_url.c_str(), 0, 0, &parts)) {
        throw std::invalid_argument("malformed media url: " + url);
    }
    const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
    std::wstring path(parts.lpszUrlPath, parts.dwUrlPathLength);
    if (parts.lpszExtraInfo != nullptr && parts.dwExtraInfoLength > 0) {
        path.append(parts.lpszExtraInfo, parts.dwExtraInfoLength);
    }

    HINTERNET session = WinHttpOpen(L"ninfer/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                    WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (session == nullptr) { throw Error(ErrorKind::RemoteUnavailable, "WinHttpOpen failed"); }
    std::vector<std::uint8_t> bytes;
    HINTERNET connection = nullptr;
    HINTERNET request = nullptr;
    do {
        connection = WinHttpConnect(session, host.c_str(), parts.nPort, 0);
        if (connection == nullptr) { break; }
        const DWORD flags = parts.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0;
        request = WinHttpOpenRequest(connection, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                     WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
        if (request == nullptr) { break; }
        DWORD redirects = policy.max_redirects > 0 ? static_cast<DWORD>(policy.max_redirects) : 0;
        WinHttpSetOption(request, WINHTTP_OPTION_REDIRECT_POLICY,
                         redirects > 0 ? const_cast<DWORD*>(&redirects) : nullptr, sizeof(DWORD));
        const int timeout = policy.timeout_ms > 0 ? policy.timeout_ms : 60'000;
        WinHttpSetTimeouts(session, policy.connect_timeout_ms, policy.connect_timeout_ms, timeout, timeout);
        if (!WinHttpSendRequest(request, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
            !WinHttpReceiveResponse(request, nullptr)) {
            break;
        }
        DWORD status = 0;
        DWORD size = sizeof(status);
        if (!WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                 WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX) ||
            status < 200 || status >= 300) {
            throw Error(ErrorKind::RemoteUnavailable, "media url returned HTTP status " + std::to_string(status));
        }
        for (;;) {
            check_control(policy);
            DWORD available = 0;
            if (!WinHttpQueryDataAvailable(request, &available) || available == 0) { break; }
            const std::size_t base = bytes.size();
            if (base + available > policy.max_bytes) {
                throw Error(ErrorKind::BudgetExceeded, "media url exceeds byte limit");
            }
            bytes.resize(base + available);
            DWORD read = 0;
            if (!WinHttpReadData(request, bytes.data() + base, available, &read)) { break; }
            bytes.resize(base + read);
            if (read == 0) { break; }
        }
    } while (false);
    if (request != nullptr) { WinHttpCloseHandle(request); }
    if (connection != nullptr) { WinHttpCloseHandle(connection); }
    WinHttpCloseHandle(session);
    return bytes;
}

} // namespace

std::vector<std::uint8_t> acquire_bytes(const Source& source, const Policy& policy) {
    if (policy.max_bytes == 0) { throw std::invalid_argument("media byte limit must be positive"); }
    check_control(policy);
    if (source.kind == SourceKind::Bytes) {
        if (source.bytes.empty()) { throw std::invalid_argument("media source is empty"); }
        if (source.bytes.size() > policy.max_bytes) {
            throw Error(ErrorKind::BudgetExceeded, "media bytes exceed byte limit");
        }
        return source.bytes;
    }
    if (source.value.empty()) { throw std::invalid_argument("media source is empty"); }
    if (source.kind == SourceKind::Url) {
        std::vector<std::uint8_t> bytes = fetch_url(source.value, policy);
        if (bytes.empty()) { throw std::invalid_argument("media source contains no data"); }
        return bytes;
    }
    if (source.kind == SourceKind::Data) {
        const std::size_t comma = source.value.find(',');
        if (!source.value.starts_with("data:") || comma == std::string::npos ||
            source.value.substr(0, comma).find(";base64") == std::string::npos) {
            throw std::invalid_argument("media data source must be a base64 data URI");
        }
        const std::size_t encoded = source.value.size() - comma - 1;
        if (encoded > (policy.max_bytes / 3 + 1) * 4) {
            throw Error(ErrorKind::BudgetExceeded, "media data exceeds byte limit");
        }
        std::vector<std::uint8_t> bytes = decode_base64(std::string_view(source.value).substr(comma + 1));
        check_control(policy);
        if (bytes.size() > policy.max_bytes) {
            throw Error(ErrorKind::BudgetExceeded, "media data exceeds byte limit");
        }
        if (bytes.empty()) { throw std::invalid_argument("media source contains no data"); }
        return bytes;
    }
    return read_path(source.value, policy);
}

} // namespace ninfer::product::media_acquire
