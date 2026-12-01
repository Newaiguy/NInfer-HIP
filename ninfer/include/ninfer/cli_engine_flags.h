// Shared front-door vocabulary for engine-level flags.
//
// The CLI (apps/cli), the OpenAI server (apps/serve_mini) and the full serve front door each used
// to parse the same knobs by hand. That is how "API cannot do 262K" and "the --kv flag does
// nothing" happened: one front door mapped a flag onto EngineOptions, another only exported an
// environment variable, and a third spelled it differently.
//
// This header is the single place that knows both the spelling and the effect of every engine-level
// flag. Front doors may add their own flags (ports, API keys, sampling) but must route anything
// that reaches the engine through apply_engine_flag().
//
// Rules encoded here:
//   * Canonical names are the long, explicit ones (--max-context, --kv-dtype, ...).
//   * The short aliases the launchers already use (--ctx, --kv, ...) are accepted and mean exactly
//     the same thing, so documentation and binaries cannot drift apart again.
//   * Values are validated at parse time; a typo must fail loudly instead of silently doing nothing.
//   * Window knobs still travel through the environment because that is where the paged-KV planner
//     reads them today; the variable name is produced only here.

#ifndef NINFER_CLI_ENGINE_FLAGS_H
#define NINFER_CLI_ENGINE_FLAGS_H

#include "ninfer/kv_window_defaults.h"
#include "ninfer/types.h"
// Draft-depth ceiling is an engine invariant; both front doors already compile with ninfer/src
// on the include path, so reuse the single definition instead of duplicating the number.
#include "models/qwen3_5/program/internal.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::cli {

namespace engine_detail {

inline std::uint32_t parse_count(std::string_view text, std::string_view label, bool allow_zero) {
    if (text.empty()) { throw std::invalid_argument(std::string("missing value for ") + std::string(label)); }
    std::size_t consumed = 0;
    long long value      = 0;
    try {
        value = std::stoll(std::string(text), &consumed);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("invalid ") + std::string(label) + ": " + std::string(text));
    }
    if (consumed != text.size() || value < 0 ||
        (!allow_zero && value == 0) ||
        static_cast<unsigned long long>(value) > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string("invalid ") + std::string(label) + ": " + std::string(text));
    }
    return static_cast<std::uint32_t>(value);
}

inline bool parse_switch(std::string_view text, std::string_view label) {
    if (text == "1" || text == "on" || text == "true" || text == "yes") { return true; }
    if (text == "0" || text == "off" || text == "false" || text == "no") { return false; }
    throw std::invalid_argument(std::string("invalid ") + std::string(label) + ": " + std::string(text));
}

inline void export_env(const char* name, std::string_view value) {
#if defined(_WIN32)
    _putenv_s(name, std::string(value).c_str());
#else
    setenv(name, std::string(value).c_str(), 1);
#endif
}

} // namespace engine_detail

inline KvCacheStorage parse_kv_storage(std::string_view text) {
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    if (text == "fp8") { return KvCacheStorage::Fp8E4M3Row256; }
    if (text == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    if (text == "k8v4") { return KvCacheStorage::Fp8KeyNvfp4Value; }
    if (text == "rk4v4-e8" || text == "rk4v4") { return KvCacheStorage::RotatedInt4KeyInt4ValueE8; }
    if (text == "rk8v4") { return KvCacheStorage::RotatedInt8KeyInt4ValueE8; }
    throw std::invalid_argument("invalid --kv-dtype: " + std::string(text) +
                                " (bf16|int8|fp8|nvfp4|k8v4|rk4v4-e8|rk8v4)");
}

inline ReasoningEffort parse_reasoning_effort(std::string_view text) {
    if (text == "none") { return ReasoningEffort::None; }
    if (text == "minimal") { return ReasoningEffort::Minimal; }
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "high") { return ReasoningEffort::High; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    if (text == "max") { return ReasoningEffort::Max; }
    throw std::invalid_argument("invalid --reasoning-effort: " + std::string(text) +
                                " (none|minimal|low|medium|high|xhigh|max)");
}

// True when the flag consumes the following argv element. Front doors use this to keep their own
// parsing loop simple; unknown flags are left for them to reject.
inline bool engine_flag_requires_value(std::string_view name) noexcept {
    return name == "--max-context" || name == "--ctx" || name == "--kv-capacity" ||
           name == "--kv-dtype" || name == "--kv" || name == "--prefill-chunk" || name == "--device" ||
           name == "--spec" || name == "--draft-tokens" || name == "--resident-tokens" ||
           name == "--sink-tokens" || name == "--archive-mib" || name == "--kv-retrieval" ||
           name == "--kv-recall-pages";
}

// Applies one engine-level flag. Returns false when the flag belongs to the front door instead
// (port, host, API key, sampling, prompting...). Throws std::invalid_argument on a bad value.
inline bool apply_engine_flag(std::string_view name, const std::string& value, EngineOptions& options) {
    using engine_detail::export_env;
    using engine_detail::parse_count;
    using engine_detail::parse_switch;

    if (name == "--max-context" || name == "--ctx") {
        const std::uint32_t context = parse_count(value, "max-context", false);
        options.max_context         = context;
        options.kv_capacity         = KvCapacityPolicy::explicit_capacity(context);
    } else if (name == "--kv-capacity") {
        if (value == "auto") {
            options.kv_capacity = KvCapacityPolicy::automatic();
        } else {
            options.kv_capacity = KvCapacityPolicy::explicit_capacity(parse_count(value, "kv-capacity", false));
        }
    } else if (name == "--kv-dtype" || name == "--kv") {
        // The engine never reads NINFER_KV; the storage format must reach EngineOptions or every
        // deployment silently runs the default bf16 cache no matter what the flag says.
        options.kv_cache = parse_kv_storage(value);
    } else if (name == "--prefill-chunk") {
        options.prefill_chunk = parse_count(value, "prefill-chunk", false);
    } else if (name == "--device") {
        const std::uint32_t device = parse_count(value, "device", true);
        options.device             = static_cast<int>(device);
    } else if (name == "--spec") {
        if (value != "mtp" && value != "dflash" && value != "dflash2" && value != "none") {
            throw std::invalid_argument("invalid --spec: " + value + " (mtp|dflash|dflash2|none)");
        }
        export_env("NINFER_SPEC", value);
    } else if (name == "--draft-tokens") {
        // 0 means "let the engine choose from the context size"; anything else is an explicit draft
        // depth. Both front doors share the same range so a launcher cannot produce a combination
        // one server accepts and the other rejects.
        const std::uint32_t drafts = parse_count(value, "draft-tokens", true);
        if (drafts > models::qwen3_5::kMaximumMtpDraftTokens) {
            throw std::invalid_argument("invalid --draft-tokens: " + value + " (0.." +
                                        std::to_string(models::qwen3_5::kMaximumMtpDraftTokens) + ")");
        }
        export_env("NINFER_DRAFT_TOKENS", value);
    } else if (name == "--resident-tokens") {
        export_env("NINFER_RESIDENT_TOKENS", value);
        static_cast<void>(parse_count(value, "resident-tokens", false));
    } else if (name == "--sink-tokens") {
        export_env("NINFER_SINK_TOKENS", value);
        static_cast<void>(parse_count(value, "sink-tokens", false));
    } else if (name == "--archive-mib") {
        const std::uint32_t mib = parse_count(value, "archive-mib", true);
        export_env("NINFER_KV_ARCHIVE_MIB", value);
        export_env("NINFER_KV_ARCHIVE", mib == 0 ? "0" : "1");
    } else if (name == "--kv-retrieval") {
        static_cast<void>(parse_switch(value, "kv-retrieval"));
        export_env("NINFER_KV_RETRIEVE", value);
    } else if (name == "--kv-recall-pages") {
        export_env("NINFER_KV_RECALL_PAGES", value);
        static_cast<void>(parse_count(value, "kv-recall-pages", false));
    } else {
        return false;
    }
    return true;
}

inline std::string_view engine_flag_usage() noexcept {
    return "[--max-context N|--ctx N] [--kv-dtype bf16|int8|fp8|nvfp4|k8v4|rk4v4-e8|rk8v4|--kv NAME]\n"
           "       [--resident-tokens N] [--sink-tokens N] [--archive-mib N]\n"
           "       [--spec mtp|dflash|dflash2] [--draft-tokens N] [--kv-retrieval 0|1]\n"
           "       [--kv-recall-pages N] [--prefill-chunk N] [--device N]";
}

} // namespace ninfer::cli

#endif // NINFER_CLI_ENGINE_FLAGS_H
