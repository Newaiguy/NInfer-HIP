// Minimal OpenAI-compatible HTTP server for the NInfer->HIP build.
//
// The probe harness (mini_main.cpp) already drives the engine, but it only speaks the command line.
// This entry keeps the same Engine setup and exposes it over HTTP so tools that expect OpenAI's API
// can talk to it: /health, /v1/models and /v1/chat/completions (text and image inputs).
//
// One request runs at a time: the engine owns a single set of KV arenas and the migration target has
// not been audited for concurrent requests yet, so the mutex is a correctness guard, not a throttle.

#include "ninfer/engine.h"
#include "ninfer/cli_engine_flags.h"
#include "ninfer/kv_window_defaults.h"

#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <optional>
#include <thread>
#include <vector>

using nlohmann::json;
using namespace ninfer;

namespace {

std::mutex g_engine_mutex;
bool g_vision_available = true;

std::string base64_decode(const std::string& encoded) {
    static const std::string alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::array<int, 256> reverse{};
    reverse.fill(-1);
    for (std::size_t index = 0; index < alphabet.size(); ++index) {
        reverse[static_cast<unsigned char>(alphabet[index])] = static_cast<int>(index);
    }
    std::string out;
    out.reserve(encoded.size() * 3 / 4 + 3);
    int accumulator = 0;
    int bits        = 0;
    for (const char character : encoded) {
        const int value = reverse[static_cast<unsigned char>(character)];
        if (value < 0) { continue; }
        accumulator = (accumulator << 6) | value;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((accumulator >> bits) & 0xFF));
        }
    }
    return out;
}

// Accepts either a data URL (base64 payload after the comma) or a bare base64 string.
bool decode_image(const std::string& url, std::string* media_type, std::vector<std::uint8_t>* bytes) {
    std::string payload = url;
    *media_type         = "image/png";
    if (url.rfind("data:", 0) == 0) {
        const std::size_t semicolon = url.find(';');
        const std::size_t comma     = url.find(',');
        if (semicolon == std::string::npos || comma == std::string::npos || comma < semicolon) {
            return false;
        }
        *media_type = url.substr(5, semicolon - 5);
        payload     = url.substr(comma + 1);
    }
    const std::string raw = base64_decode(payload);
    if (raw.empty()) { return false; }
    bytes->assign(raw.begin(), raw.end());
    return true;
}

ChatRole parse_role(const std::string& role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    return ChatRole::User;
}

std::string finish_reason_name(FinishReason reason) {
    switch (reason) {
        case FinishReason::OutputLimit: return "length";
        case FinishReason::ContextCapacity: return "length";
        case FinishReason::StopToken: return "stop";
        case FinishReason::StopString: return "stop";
        case FinishReason::Cancelled: return "stop";
        case FinishReason::None: return "stop";
    }
    return "stop";
}

std::string error_body(const std::string& message, const char* type) {
    json body;
    body["error"] = json{{"message", message}, {"type", type}, {"code", nullptr}};
    return body.dump();
}

// A prompt that does not fit is a client error, not an engine fault: the caller can shorten it.
// Anything else thrown by prepare()/generate() stays a 500 so real engine faults stay visible.
bool is_request_too_large(const std::string& message) {
    return message.find("exceeds") != std::string::npos &&
           (message.find("max_context") != std::string::npos ||
            message.find("reservation") != std::string::npos);
}

// Chunk stream shared between the generation worker and the HTTP writer.
class ChunkQueue {
public:
    void push(std::string text) {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            items_.push_back(std::move(text));
        }
        ready_.notify_one();
    }

    void close() {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

    bool pop(std::string* out) {
        std::unique_lock<std::mutex> guard(mutex_);
        ready_.wait(guard, [this] { return closed_ || !items_.empty(); });
        if (items_.empty()) { return false; }
        *out = std::move(items_.front());
        items_.pop_front();
        return true;
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::string> items_;
    bool closed_ = false;
};

std::string sse_chunk(const std::string& id, const std::string& model, const char* field,
                      const std::string& text, bool first) {
    json payload;
    payload["id"]      = id;
    payload["object"]  = "chat.completion.chunk";
    payload["created"] = 0;
    payload["model"]   = model;
    json delta         = json::object();
    if (first) { delta["role"] = "assistant"; }
    delta[field] = text;
    payload["choices"] = json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}});
    return "data: " + payload.dump() + "\n\n";
}

// Forwards engine output deltas to the HTTP chunk queue as they are produced.
class SseSink : public OutputSink {
public:
    SseSink(std::shared_ptr<ChunkQueue> queue, std::string id, std::string model)
        : queue_(std::move(queue)), id_(std::move(id)), model_(std::move(model)) {}

    void start(GenerationStart) override {
        queue_->push(sse_chunk(id_, model_, "content", "", true));
    }
    void progress(PromptProgress) override {}
    void timing(GenerationTimingObservation) override {}

    void publish(OutputDelta delta) override {
        const char* field =
            delta.channel == OutputChannel::Reasoning ? "reasoning_content" : "content";
        queue_->push(sse_chunk(id_, model_, field, delta.text, false));
    }

private:
    std::shared_ptr<ChunkQueue> queue_;
    std::string id_;
    std::string model_;
};

ReasoningEffort parse_effort_name(const std::string& name) {
    if (name == "none" || name == "off") return ReasoningEffort::None;
    if (name == "low" || name == "minimal") return ReasoningEffort::Low;
    if (name == "medium" || name == "mid") return ReasoningEffort::Medium;
    if (name == "xhigh" || name == "high" || name == "max") return ReasoningEffort::XHigh;
    throw std::invalid_argument("unsupported reasoning_effort: " + name +
                                " (this artifact accepts low|medium|xhigh, or none)");
}

void apply_thinking(PromptOptions& options, bool think,
                    const std::optional<ReasoningEffort>& effort) {
    if (effort.has_value()) {
        options.reasoning_effort = *effort;
        options.enable_thinking  = (*effort != ReasoningEffort::None);
    } else {
        options.enable_thinking = think;
    }
}

using ToolCallContract = models::qwen3_5::frontend::ToolCallOutputContract;

// OpenAI-shaped array for a finished assistant message.
json tool_calls_json(const std::vector<GeneratedToolCall>& calls) {
    json out = json::array();
    for (std::size_t index = 0; index < calls.size(); ++index) {
        out.push_back(json{{"id", "call_" + std::to_string(index)},
                           {"type", "function"},
                           {"function", json{{"name", calls.at(index).name},
                                             {"arguments", calls.at(index).arguments_json}}}});
    }
    return out;
}

// Streaming deltas for the same calls: the first frame of each call carries id/type/name, the
// arguments ride along whole because they are already a complete JSON string here.
json tool_call_deltas_json(const std::vector<GeneratedToolCall>& calls) {
    json out = json::array();
    for (std::size_t index = 0; index < calls.size(); ++index) {
        out.push_back(json{{"index", index},
                           {"id", "call_" + std::to_string(index)},
                           {"type", "function"},
                           {"function", json{{"name", calls.at(index).name},
                                             {"arguments", calls.at(index).arguments_json}}}});
    }
    return out;
}

// Fills options.tool_jsons from the request and reports whether calls must be parsed back out.
// tool_choice "none" disables the whole path; an explicit function choice is not enforced here
// because the engine has no constrained-decoding hook, the template-level rule is what Qwen uses.
// `bare` receives the inner function object of every tool: the template wants the OpenAI wrapper
// (it dumps each entry as JSON), while the output contract compiles names straight from the
// definition, so a wrapper there leaves the contract empty and every call is dropped.
bool parse_tools(const json& body, PromptOptions& options, std::vector<std::string>& bare) {
    if (!body.contains("tools") || body.at("tools").is_null()) {
        return false;
    }
    const auto& tools = body.at("tools");
    if (!tools.is_array()) {
        throw std::invalid_argument("tools must be an array");
    }
    if (body.contains("tool_choice") && !body.at("tool_choice").is_null()) {
        const auto& choice = body.at("tool_choice");
        if (choice.is_string()) {
            const std::string mode = choice.get<std::string>();
            if (mode == "none") {
                return false;
            }
            if (mode != "auto" && mode != "required") {
                throw std::invalid_argument("tool_choice must be auto, none, required, or a function object");
            }
        } else if (!choice.is_object()) {
            throw std::invalid_argument("tool_choice must be a string or an object");
        }
    }
    for (const auto& tool : tools) {
        if (!tool.is_object()) {
            throw std::invalid_argument("each entry of tools must be an object");
        }
        // Accept both {"type":"function","function":{...}} and a bare function object.
        if (tool.contains("function") && tool.at("function").is_object()) {
            options.tool_jsons.push_back(tool.dump());
            bare.push_back(tool.at("function").dump());
            continue;
        }
        if (!tool.contains("name") || !tool.at("name").is_string()) {
            throw std::invalid_argument("each tool needs a function name");
        }
        options.tool_jsons.push_back(json{{"type", "function"}, {"function", tool}}.dump());
        bare.push_back(tool.dump());
    }
    return !options.tool_jsons.empty();
}

// Holds ordinary content back until terminal time: a tool call is only recognisable once its
// closing marker arrived, and a client must never receive half a marker as assistant text.
class ToolBufferedSink : public OutputSink {
public:
    ToolBufferedSink(std::shared_ptr<ChunkQueue> queue, std::string id, std::string model)
        : queue_(std::move(queue)), id_(std::move(id)), model_(std::move(model)) {}

    void start(GenerationStart) override {
        queue_->push(sse_chunk(id_, model_, "content", "", true));
    }
    void progress(PromptProgress) override {}
    void timing(GenerationTimingObservation) override {}

    void publish(OutputDelta delta) override {
        if (std::getenv("NINFER_TOOL_TRACE") != nullptr) {
            std::fprintf(stderr, "[tool-trace] channel=%d text=%s\n",
                         static_cast<int>(delta.channel), delta.text.c_str());
        }
        if (delta.channel == OutputChannel::Reasoning) {
            queue_->push(sse_chunk(id_, model_, "reasoning_content", delta.text, false));
            return;
        }
        content_ += delta.text;
    }

    const std::string& content() const { return content_; }

private:
    std::shared_ptr<ChunkQueue> queue_;
    std::string id_;
    std::string model_;
    std::string content_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <artifact> [--ctx N] [--kv rk4v4-e8] [--port 8080] [--host 127.0.0.1]\n"
                     "       [--kv-retrieval 1] [--resident-tokens N] [--archive-mib N] [--api-key KEY]\n"
                     "       [--think|--no-think] [--effort none|low|medium|xhigh]\n",
                     argv[0]);
        return 2;
    }

    EngineOptions options;
    options.artifact_path = argv[1];

    std::string host   = "127.0.0.1";
    int port           = 8080;
    std::string api_key;
    std::string model_name = "ninfer-qwen3";
    bool default_think            = true;
    bool want_vision              = true;
    bool lazy_vision              = false;
    // Context-cache (stable-prefix reuse) host budget in MiB. -1 keeps the engine default.
    long cache_mib                = -1;
    bool kv_explicit              = false;
    std::optional<ReasoningEffort> default_effort = ReasoningEffort::Medium;  // default tier: medium

    try {
    for (int index = 2; index < argc; ++index) {
        const std::string argument = argv[index];
        auto next                  = [&]() -> std::string {
            return (index + 1 < argc) ? argv[++index] : std::string{};
        };
        if (argument == "--port") {
            port = std::stoi(next());
        } else if (argument == "--host") {
            host = next();
        } else if (argument == "--api-key") {
            api_key = next();
        } else if (argument == "--vision") {
            want_vision = true;
        } else if (argument == "--no-vision") {
            want_vision = false;
        } else if (argument == "--vision-lazy") {
            // Keep the vision tower in host memory and bind its device workspace on first use.
            lazy_vision = true;
        } else if (argument == "--model-name") {
            model_name = next();
        } else if (argument == "--cache-mib") {
            cache_mib = std::stol(next());
        } else if (argument == "--think") {
            default_think = true;
            default_effort.reset();
        } else if (argument == "--no-think") {
            default_think = false;
            default_effort.reset();
        } else if (argument == "--effort") {
            default_effort = parse_effort_name(next());
            default_think  = (*default_effort != ReasoningEffort::None);
        } else if (argument == "--kv" || argument == "--kv-dtype") {
            // Engine-level flags go through the shared layer (same meaning as the CLI).
            static_cast<void>(cli::apply_engine_flag(argument, next(), options));
            kv_explicit = true;
        } else if (cli::engine_flag_requires_value(argument)) {
            // Engine-level flags go through the shared layer: the CLI and both servers must give the
            // same flag the same meaning (a hand-rolled --kv used to only export an unread variable).
            static_cast<void>(cli::apply_engine_flag(argument, next(), options));
        } else {
            std::fprintf(stderr, "[serve] ignoring unknown argument %s\n", argument.c_str());
        }
    }
    } catch (const std::exception& error) {
        // A bad flag must read as a bad flag, not as an abort with an empty log.
        std::fprintf(stderr, "[serve] error: %s\n", error.what());
        const std::string_view flags = cli::engine_flag_usage();
        std::fprintf(stderr, "engine flags:\n       %.*s\n", static_cast<int>(flags.size()),
                     flags.data());
        return 2;
    }

    // Windowed KV memory ("kvmem" port) defaults to rk8v4 unless the operator named a storage;
    // the CLI harness has the same rule, so both front doors agree. See kv_window_defaults.h.
    default_resident_window_kv_storage(options, kv_explicit);

    std::fprintf(stderr, "[serve] loading %s\n", options.artifact_path.c_str());
    options.enable_vision = want_vision;
    options.vision_lazy = lazy_vision;
    if (cache_mib >= 0) {
        // Pinned host KV for the stable-prefix cache. The engine default is 8 GiB, which this
        // box cannot spare next to the weights and the archive, so the cache silently misses and
        // every agent turn re-prefills its whole context.
        options.context_cache.enabled = cache_mib > 0;
        if (cache_mib > 0) {
            options.context_cache.host_kv_capacity_bytes =
                static_cast<std::size_t>(cache_mib) << 20;
        }
        std::fprintf(stderr, "[serve] context cache: %s%ld MiB\n",
                     cache_mib > 0 ? "" : "disabled, was ", cache_mib > 0 ? cache_mib : 0L);
    }
    // Pristine copy for the text-only retry; options itself is moved into the first attempt.
    EngineOptions text_only = options;
    text_only.enable_vision = false;
    std::unique_ptr<Engine> engine;
    try {
        engine = std::make_unique<Engine>(std::move(options));
    } catch (const std::exception& error) {
        // Text-only retry keeps every context option: a default-constructed fallback used to
        // silently drop --ctx/--resident-tokens and leave the server at 2048 tokens.
        std::fprintf(stderr,
                     "[serve] vision unavailable (%s); retrying text-only with the same context\n",
                     error.what());
        try {
            engine             = std::make_unique<Engine>(std::move(text_only));
            g_vision_available = false;
        } catch (const std::exception& fatal) {
            std::fprintf(stderr, "[serve] fatal: %s\n", fatal.what());
            std::fprintf(stderr,
                         "[serve] hint: raise the KV window instead of the resident set -- add"
                         " --resident-tokens (e.g. 16384) and --archive-mib\n");
            return 1;
        }
    }
    std::fprintf(stderr, "[serve] engine ready (vision=%s)\n", g_vision_available ? "on" : "off");

    httplib::Server server;

    auto authorized = [&api_key](const httplib::Request& request) {
        if (api_key.empty()) { return true; }
        const auto header = request.get_header_value("Authorization");
        return header == ("Bearer " + api_key);
    };

    server.Get("/health", [](const httplib::Request&, httplib::Response& response) {
        response.set_content("{\"status\":\"ok\"}", "application/json");
    });

    server.Get("/v1/models", [&model_name](const httplib::Request&, httplib::Response& response) {
        json models;
        models["object"] = "list";
        models["data"]   = json::array({{{"id", model_name},
                                         {"object", "model"},
                                         {"owned_by", "ninfer"},
                                         {"created", 0}}});
        response.set_content(models.dump(), "application/json");
    });

    server.Post("/v1/chat/completions", [&](const httplib::Request& request,
                                            httplib::Response& response) {
        if (!authorized(request)) {
            response.status = 401;
            response.set_content(error_body("invalid api key", "invalid_request_error"),
                                 "application/json");
            return;
        }

        json body;
        try {
            body = json::parse(request.body);
        } catch (const std::exception& error) {
            response.status = 400;
            response.set_content(error_body(std::string("invalid JSON: ") + error.what(),
                                            "invalid_request_error"),
                                 "application/json");
            return;
        }

        // A client mistake must not surface as a 500: everything below reads the body through
        // json accessors that throw on the wrong shape, and letting those escape turned
        // "messages": "not-a-list" into "internal_error".
        if (!body.is_object()) {
            response.status = 400;
            response.set_content(error_body("request body must be a JSON object",
                                            "invalid_request_error"),
                                 "application/json");
            return;
        }
        if (body.contains("messages") && !body.at("messages").is_array()) {
            response.status = 400;
            response.set_content(error_body("messages must be an array of message objects",
                                            "invalid_request_error"),
                                 "application/json");
            return;
        }

        PromptInput input;
        // Stable-prefix reuse: an agent client resends the whole conversation every turn. With a
        // session key the engine keeps the already-prefilled prefix and only prefills the delta;
        // without one, every turn re-reads the whole 30-45K context (~620 tok/s = 50-75 s).
        {
            std::string session = request.get_header_value("X-Session-Id");
            if (session.empty() && body.contains("user") && body.at("user").is_string()) {
                session = body.at("user").get<std::string>();
            }
            input.context_cache.session_key = session.empty() ? std::string("default") : session;
        }
        bool think = body.value("enable_thinking", default_think);
        std::optional<ReasoningEffort> effort = default_effort;
        std::string effort_text;
        if (body.contains("reasoning_effort") && !body.at("reasoning_effort").is_null()) {
            if (!body.at("reasoning_effort").is_string()) {
                response.status = 400;
                response.set_content(error_body("reasoning_effort must be a string",
                                                "invalid_request_error"),
                                     "application/json");
                return;
            }
            effort_text = body.at("reasoning_effort").get<std::string>();
        } else if (body.contains("chat_template_kwargs") &&
                   body.at("chat_template_kwargs").is_object() &&
                   body.at("chat_template_kwargs").contains("reasoning_effort") &&
                   body.at("chat_template_kwargs").at("reasoning_effort").is_string()) {
            effort_text = body.at("chat_template_kwargs").at("reasoning_effort").get<std::string>();
        }
        if (!effort_text.empty()) {
            try {
                effort = parse_effort_name(effort_text);
                think  = (*effort != ReasoningEffort::None);
            } catch (const std::exception& error) {
                response.status = 400;
                response.set_content(error_body(error.what(), "invalid_request_error"),
                                     "application/json");
                return;
            }
        }
        apply_thinking(input.options, think, effort);

        bool tools_enabled = false;
        std::vector<std::string> tool_definitions;
        try {
            tools_enabled = parse_tools(body, input.options, tool_definitions);
        } catch (const std::exception& error) {
            response.status = 400;
            response.set_content(error_body(error.what(), "invalid_request_error"),
                                 "application/json");
            return;
        }
        std::shared_ptr<const ToolCallContract> tool_contract;
        if (tools_enabled) {
            tool_contract = models::qwen3_5::frontend::build_tool_call_output_contract(
                tool_definitions, true);
        }
        constexpr std::size_t kMaxToolNameLength = 64;

        const auto messages = body.value("messages", json::array());
        for (const auto& message : messages) {
            if (!message.is_object()) {
                response.status = 400;
                response.set_content(error_body("each entry of messages must be an object",
                                                "invalid_request_error"),
                                     "application/json");
                return;
            }
            ChatMessage out;
            out.role = parse_role(message.value("role", "user"));
            const auto& content = message.contains("content") ? message.at("content") : json();
            if (content.is_string()) {
                out.parts.push_back(MessagePart{MessagePartKind::Text, content.get<std::string>(), {}});
            } else if (content.is_array()) {
                for (const auto& part : content) {
                    const std::string type = part.value("type", "");
                    if (type == "text") {
                        out.parts.push_back(MessagePart{MessagePartKind::Text,
                                                        part.value("text", std::string{}), {}});
                    } else if (type == "image_url" && part.contains("image_url")) {
                        const std::string url =
                            part.at("image_url").value("url", std::string{});
                        OwnedMedia media;
                        media.kind = MediaKind::Image;
                        if (!decode_image(url, &media.media_type, &media.bytes)) {
                            response.status = 400;
                            response.set_content(
                                error_body("unsupported image payload; send a base64 data URL",
                                           "invalid_request_error"),
                                "application/json");
                            return;
                        }
                        out.parts.push_back(MessagePart{MessagePartKind::Media, {}, std::move(media)});
                    }
                }
            }
            input.messages.push_back(std::move(out));
        }

        if (input.messages.empty()) {
            response.status = 400;
            response.set_content(error_body("messages must not be empty", "invalid_request_error"),
                                 "application/json");
            return;
        }

        ninfer::RequestOptions req_opts;
        // Tool-call markup is model output, not chat scaffolding: without this the detokenizer
        // drops the <tool_call> markers as special tokens and the assistant message comes back
        // empty even though the model did emit a call.
        req_opts.output.preserve_special_tokens = tools_enabled;
        req_opts.output.tool_name_max_length    = static_cast<std::uint32_t>(kMaxToolNameLength);
        const std::uint32_t max_tokens =
            body.contains("max_tokens") ? body.value("max_tokens", 0U) : body.value("max_completion_tokens", 0U);
        // 0 (or a missing field) means "no explicit limit" from the caller: give the turn the same
        // working budget the CLI uses instead of asking the engine for zero tokens.
        req_opts.execution.requested_output_tokens = max_tokens != 0U ? max_tokens : 8192U;
    // Reuse the engine's stable-prefix cache. Agent clients (Hermes, any OpenAI SDK)
    // resend the whole conversation every turn: without this every request re-prefills
    // the full 30-45K context at ~600 t/s, i.e. 50-75 s per turn, which in a wall-clock
    // measurement looks exactly like "decode collapsed to 1 tok/s".
    req_opts.execution.allow_prefix_reuse = true;
        // Greedy by default (fastest on this artifact); request fields override.
  req_opts.execution.sampling.presence_penalty   = 0.0F;
  req_opts.execution.sampling.frequency_penalty  = 0.0F;
  if (body.contains("top_k") && !body.at("top_k").is_null()) {
    req_opts.execution.sampling.top_k = body.value("top_k", 20);
  }
  if (body.contains("presence_penalty") && !body.at("presence_penalty").is_null()) {
    req_opts.execution.sampling.presence_penalty = body.value("presence_penalty", 0.0F);
  }
  if (body.contains("frequency_penalty") && !body.at("frequency_penalty").is_null()) {
    req_opts.execution.sampling.frequency_penalty = body.value("frequency_penalty", 0.0F);
  }
  if (body.contains("temperature") && !body.at("temperature").is_null()) {
            req_opts.execution.sampling.temperature = body.value("temperature", 0.0F);
        }
        if (body.contains("top_p") && !body.at("top_p").is_null()) {
            req_opts.execution.sampling.top_p = body.value("top_p", 1.0F);
        }
        if (body.contains("seed") && !body.at("seed").is_null()) {
            req_opts.execution.sampling.seed =
                static_cast<std::uint64_t>(body.value("seed", 0));
        }
        if (body.contains("stop")) {
            const auto& stop = body.at("stop");
            if (stop.is_string()) {
                req_opts.stop.strings.push_back(StopString{stop.get<std::string>()});
            } else if (stop.is_array()) {
                for (const auto& entry : stop) {
                    if (entry.is_string()) {
                        req_opts.stop.strings.push_back(StopString{entry.get<std::string>()});
                    }
                }
            }
        }

        const std::string request_id = "chatcmpl-local";
        const bool streaming         = body.value("stream", false);

        if (streaming) {
            auto queue = std::make_shared<ChunkQueue>();
            std::shared_ptr<OutputSink> sink;
            std::shared_ptr<ToolBufferedSink> tool_sink;
            if (tool_contract) {
                tool_sink = std::make_shared<ToolBufferedSink>(queue, request_id, model_name);
                sink      = tool_sink;
            } else {
                sink = std::make_shared<SseSink>(queue, request_id, model_name);
            }
            std::thread worker([&engine, &model_name, queue, sink, tool_sink,
                                contract = tool_contract, opts = req_opts,
                                in = std::move(input), id = request_id]() mutable {
                try {
                    std::lock_guard<std::mutex> guard(g_engine_mutex);
                    PreparedPrompt prepared = engine->prepare(std::move(in));
                    const GenerationResult result =
                        engine->generate(std::move(prepared), opts, sink.get());

                    std::vector<GeneratedToolCall> calls = result.tool_calls;
                    std::string content = result.content;
                    if (calls.empty() && contract && tool_sink) {
                        // Fallback only: the engine normally hands back parsed calls already.
                        const auto parsed = models::qwen3_5::frontend::parse_qwen_tool_call_output(
                            content, kMaxToolNameLength, *contract);
                        calls   = parsed.tool_calls;
                        content = parsed.content;
                    }
                    if (!calls.empty()) {
                        json frame;
                        frame["id"]      = id;
                        frame["object"]  = "chat.completion.chunk";
                        frame["created"] = 0;
                        frame["model"]   = model_name;
                        frame["choices"] = json::array(
                            {{{"index", 0},
                              {"delta", json{{"tool_calls", tool_call_deltas_json(calls)}}},
                              {"finish_reason", nullptr}}});
                        queue->push("data: " + frame.dump() + "\n\n");
                    } else if (tool_sink && !content.empty()) {
                        queue->push(sse_chunk(id, model_name, "content", content, false));
                    }

                    json tail;
                    tail["id"]      = id;
                    tail["object"]  = "chat.completion.chunk";
                    tail["created"] = 0;
                    tail["model"]   = model_name;
                    tail["choices"] = json::array(
                        {{{"index", 0},
                          {"delta", json::object()},
                          {"finish_reason", calls.empty()
                                                ? finish_reason_name(result.finish_reason)
                                                : "tool_calls"}}});
                    queue->push("data: " + tail.dump() + "\n\n");
                } catch (const std::exception& error) {
                    const std::string message = error.what();
                    json failure;
                    failure["error"] = json{
                        {"message", message},
                        {"type", is_request_too_large(message) ? "invalid_request_error"
                                                              : "internal_error"}};
                    queue->push("data: " + failure.dump() + "\n\n");
                }
                queue->push("data: [DONE]\n\n");
                queue->close();
            });
            worker.detach();

            response.set_chunked_content_provider(
                "text/event-stream", [queue](std::size_t, httplib::DataSink& data_sink) {
                    std::string chunk;
                    if (!queue->pop(&chunk)) { return false; }
                    return data_sink.write(chunk.data(), chunk.size());
                });
            response.set_header("Cache-Control", "no-cache");
            response.set_header("X-Accel-Buffering", "no");
            return;
        }

        try {
            std::lock_guard<std::mutex> guard(g_engine_mutex);
            PreparedPrompt prepared = engine->prepare(std::move(input));
            const GenerationResult result = engine->generate(std::move(prepared), req_opts);
            if (std::getenv("NINFER_TOOL_TRACE") != nullptr) {
                std::fprintf(stderr, "[tool-trace] nonstream finish=%d tokens=%zu content=%s\n",
                             static_cast<int>(result.finish_reason),
                             result.generated_token_ids.size(), result.content.c_str());
            }

            if (streaming) {
                // One delta carrying the finished text: OpenAI clients accept it, and per-token
                // streaming needs a sink that is not worth wiring before the API is validated.
                std::string out;
                auto chunk = [&](const std::string& text, const char* finish, bool first) {
                    json delta;
                    delta["id"]      = request_id;
                    delta["object"]  = "chat.completion.chunk";
                    delta["created"] = 0;
                    delta["model"]   = model_name;
                    delta["choices"] = json::array({{{"index", 0},
                                                     {"delta", first ? json{{"role", "assistant"},
                                                                            {"content", text}}
                                                                      : json{{"content", text}}},
                                                     {"finish_reason", finish}}});
                    out += "data: " + delta.dump() + "\n\n";
                };
                chunk(result.content, nullptr, true);
                chunk("", finish_reason_name(result.finish_reason).c_str(), false);
                out += "data: [DONE]\n\n";
                response.set_content(out, "text/event-stream");
                response.set_header("Cache-Control", "no-cache");
                return;
            }

            std::vector<GeneratedToolCall> calls = result.tool_calls;
            std::string content = result.content;
            if (calls.empty() && tool_contract) {
                // Fallback only: the engine normally hands back parsed calls already.
                const auto parsed = models::qwen3_5::frontend::parse_qwen_tool_call_output(
                    content, kMaxToolNameLength, *tool_contract);
                calls   = parsed.tool_calls;
                content = parsed.content;
            }
            json message = json{{"role", "assistant"}};
            message["content"] = calls.empty() ? json(content) : json(nullptr);
            if (!calls.empty()) {
                message["tool_calls"] = tool_calls_json(calls);
            }

            json answer;
            answer["id"]      = request_id;
            answer["object"]  = "chat.completion";
            answer["created"] = 0;
            answer["model"]   = model_name;
            answer["choices"] = json::array(
                {{{"index", 0},
                  {"message", message},
                  {"finish_reason", calls.empty() ? finish_reason_name(result.finish_reason)
                                                  : "tool_calls"}}});
            answer["usage"] = json{{"prompt_tokens", result.prompt.prompt_tokens},
                                   {"completion_tokens", result.generated_token_ids.size()},
                                   {"total_tokens", result.prompt.prompt_tokens +
                                                        result.generated_token_ids.size()}};
            response.set_content(answer.dump(), "application/json");
        } catch (const std::exception& error) {
            const std::string message = error.what();
            if (is_request_too_large(message)) {
                response.status = 400;
                response.set_content(error_body(message, "invalid_request_error"),
                                     "application/json");
                return;
            }
            response.status = 500;
            response.set_content(error_body(message, "internal_error"), "application/json");
        }
    });

    std::fprintf(stderr, "[serve] listening on http://%s:%d\n", host.c_str(), port);
    if (!server.listen(host.c_str(), port)) {
        std::fprintf(stderr, "[serve] failed to bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}
