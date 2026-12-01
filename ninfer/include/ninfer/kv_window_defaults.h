// Windowed KV memory ("kvmem" port) front-door defaults.
//
// NINFER_RESIDENT_TOKENS keeps a bounded resident window of a much larger logical history
// (models/qwen3_5/execution/kv_window.h). That mode wants the compact int8-key/int4-value cache
// rather than the bf16 default, and rk8v4 is the correctness path for the window
// (docs/kvmem-port-plan.md). A front door that did not choose a storage explicitly gets rk8v4;
// an explicit --kv / --kv-dtype always wins. Kept in its own header so front doors can use the
// rule without pulling in the full engine flag vocabulary.

#ifndef NINFER_KV_WINDOW_DEFAULTS_H
#define NINFER_KV_WINDOW_DEFAULTS_H

#include "ninfer/types.h"

#include <cstdlib>

namespace ninfer {

template <typename Options>
inline void default_resident_window_kv_storage(Options& options, bool kv_explicit) {
    if (kv_explicit || options.kv_cache != KvCacheStorage::BFloat16) { return; }
    const char* env = std::getenv("NINFER_RESIDENT_TOKENS");
    if (env == nullptr || env[0] == '\0') { return; }
    const unsigned long window = std::strtoul(env, nullptr, 10);
    if (window == 0 || window >= options.max_context) { return; }
    options.kv_cache = KvCacheStorage::RotatedInt8KeyInt4ValueE8;
}

} // namespace ninfer

#endif // NINFER_KV_WINDOW_DEFAULTS_H