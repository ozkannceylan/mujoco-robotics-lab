/*
 * Native compiled PLC runtime server wrapping STruC++-generated Program_MAIN.
 *
 * Non-safety-rated behavioral stand-in runtime for simulation coupling only.
 * No PL, Category, SIL, or PFH claim is made.
 *
 * Protocol: newline-delimited JSON over Unix domain socket (preferred) or
 * 127.0.0.1 TCP. Single client, single writer.
 *
 * CRC-32/ISO-HDLC (zlib compatible) canonical payload rule:
 *   Python computes crc32 over UTF-8 bytes of:
 *     json.dumps(payload_without_crc32, separators=(",", ":"), sort_keys=True)
 *   and transmits canonical[:-1] + ',"crc32":<uint>}'.
 *   This server strips the top-level "crc32" member textually (along with its
 *   adjacent comma) to recover the exact canonical bytes and verifies CRC-32.
 */

#include "gen.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr size_t kMaxLineBytes = 16384;

uint32_t crc32_ieee(const char* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint8_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

std::string format_double(double v) {
    if (std::isnan(v)) {
        return "\"nan\"";
    }
    if (std::isinf(v)) {
        return (v < 0.0) ? "\"-inf\"" : "\"inf\"";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", c);
                    out += esc;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

struct JsonValue {
    enum class Kind { Bool, Int, Number, Array, String };
    Kind kind = Kind::Bool;
    bool bool_val = false;
    int64_t int_val = 0;
    bool is_int = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
};

class StrictJsonParser {
public:
    explicit StrictJsonParser(const std::string& src) : s_(src), pos_(0) {}

    bool parse_flat_object(std::map<std::string, JsonValue>& out, std::string& err) {
        skip_ws();
        if (!consume('{')) {
            err = "expected_object_open";
            return false;
        }
        skip_ws();
        if (peek() == '}') {
            pos_++;
            skip_ws();
            if (pos_ != s_.size()) {
                err = "trailing_characters";
                return false;
            }
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) {
                return false;
            }
            if (out.find(key) != out.end()) {
                err = "duplicate_key:" + key;
                return false;
            }
            skip_ws();
            if (!consume(':')) {
                err = "expected_colon";
                return false;
            }
            skip_ws();
            JsonValue val;
            if (!parse_value(val, false, err)) {
                return false;
            }
            out.emplace(std::move(key), std::move(val));
            skip_ws();
            if (peek() == ',') {
                pos_++;
                continue;
            }
            if (peek() == '}') {
                pos_++;
                break;
            }
            err = "expected_comma_or_close_brace";
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing_characters";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_;

    char peek() const {
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    void skip_ws() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                pos_++;
            } else {
                break;
            }
        }
    }

    bool consume(char expected) {
        if (peek() == expected) {
            pos_++;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (!consume('"')) {
            err = "expected_string";
            return false;
        }
        out.clear();
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20) {
                err = "unescaped_control_char";
                return false;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    err = "unterminated_escape";
                    return false;
                }
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default:
                        err = "unsupported_escape";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        err = "unterminated_string";
        return false;
    }

    bool parse_number(JsonValue& val, std::string& err) {
        size_t start = pos_;
        if (peek() == '-') {
            pos_++;
        }
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "invalid_number";
            return false;
        }
        if (s_[pos_] == '0') {
            pos_++;
            if (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "leading_zero_in_number";
                return false;
            }
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                pos_++;
            }
        }
        bool has_frac_or_exp = false;
        if (peek() == '.') {
            has_frac_or_exp = true;
            pos_++;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid_fraction";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                pos_++;
            }
        }
        if (peek() == 'e' || peek() == 'E') {
            has_frac_or_exp = true;
            pos_++;
            if (peek() == '+' || peek() == '-') {
                pos_++;
            }
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid_exponent";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                pos_++;
            }
        }

        std::string tok = s_.substr(start, pos_ - start);
        if (!has_frac_or_exp) {
            errno = 0;
            char* endptr = nullptr;
            long long iv = std::strtoll(tok.c_str(), &endptr, 10);
            if (errno == 0 && endptr == tok.c_str() + tok.size()) {
                val.kind = JsonValue::Kind::Int;
                val.is_int = true;
                val.int_val = static_cast<int64_t>(iv);
                val.num_val = static_cast<double>(iv);
                return true;
            }
        }
        errno = 0;
        char* endptr = nullptr;
        double dv = std::strtod(tok.c_str(), &endptr);
        if (endptr != tok.c_str() + tok.size() || !std::isfinite(dv)) {
            err = "number_overflow_or_invalid";
            return false;
        }
        val.kind = JsonValue::Kind::Number;
        val.is_int = false;
        val.num_val = dv;
        return true;
    }

    bool parse_value(JsonValue& val, bool in_array, std::string& err) {
        char c = peek();
        if (c == 't') {
            if (s_.compare(pos_, 4, "true") == 0) {
                pos_ += 4;
                val.kind = JsonValue::Kind::Bool;
                val.bool_val = true;
                return true;
            }
            err = "invalid_literal";
            return false;
        }
        if (c == 'f') {
            if (s_.compare(pos_, 5, "false") == 0) {
                pos_ += 5;
                val.kind = JsonValue::Kind::Bool;
                val.bool_val = false;
                return true;
            }
            err = "invalid_literal";
            return false;
        }
        if (c == '"') {
            val.kind = JsonValue::Kind::String;
            return parse_string(val.str_val, err);
        }
        if (c == '[') {
            if (in_array) {
                err = "nested_array_not_allowed";
                return false;
            }
            pos_++;
            val.kind = JsonValue::Kind::Array;
            skip_ws();
            if (peek() == ']') {
                pos_++;
                return true;
            }
            while (true) {
                skip_ws();
                JsonValue elem;
                if (!parse_value(elem, true, err)) {
                    return false;
                }
                val.arr_val.push_back(std::move(elem));
                skip_ws();
                if (peek() == ',') {
                    pos_++;
                    continue;
                }
                if (peek() == ']') {
                    pos_++;
                    return true;
                }
                err = "expected_comma_or_close_bracket";
                return false;
            }
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(val, err);
        }
        err = "unexpected_value_token";
        return false;
    }
};

// Strip the top-level "crc32" member textually to reconstruct the exact
// canonical payload bytes before crc32 was appended.
bool strip_crc32_field(const std::string& line, std::string& canonical_out) {
    size_t i = 0;
    size_t n = line.size();
    while (i < n && std::isspace(static_cast<unsigned char>(line[i]))) {
        i++;
    }
    if (i >= n || line[i] != '{') {
        return false;
    }

    int depth = 0;
    bool in_str = false;
    bool esc = false;
    size_t key_start = 0;
    bool found_crc_key = false;
    size_t crc_member_start = 0;
    size_t crc_member_end = 0;
    bool has_prev_member = false;
    size_t comma_before_crc = std::string::npos;

    while (i < n) {
        char c = line[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
                if (depth == 1) {
                    std::string key = line.substr(key_start + 1, i - key_start - 1);
                    size_t j = i + 1;
                    while (j < n && std::isspace(static_cast<unsigned char>(line[j]))) {
                        j++;
                    }
                    if (j < n && line[j] == ':' && key == "crc32") {
                        found_crc_key = true;
                        crc_member_start = key_start;
                        j++;
                        while (j < n && std::isspace(static_cast<unsigned char>(line[j]))) {
                            j++;
                        }
                        if (j >= n || !std::isdigit(static_cast<unsigned char>(line[j]))) {
                            return false;
                        }
                        while (j < n && std::isdigit(static_cast<unsigned char>(line[j]))) {
                            j++;
                        }
                        crc_member_end = j;
                        i = j;
                        continue;
                    }
                }
            }
            i++;
            continue;
        }

        if (c == '"') {
            in_str = true;
            if (depth == 1) {
                key_start = i;
            }
        } else if (c == '{' || c == '[') {
            depth++;
        } else if (c == '}' || c == ']') {
            depth--;
        } else if (c == ',' && depth == 1) {
            if (!found_crc_key) {
                has_prev_member = true;
                comma_before_crc = i;
            }
        }
        i++;
    }

    if (!found_crc_key) {
        return false;
    }

    size_t after = crc_member_end;
    while (after < n && std::isspace(static_cast<unsigned char>(line[after]))) {
        after++;
    }
    if (has_prev_member && comma_before_crc != std::string::npos) {
        canonical_out = line.substr(0, comma_before_crc) + line.substr(crc_member_end);
        return true;
    }
    if (after < n && line[after] == ',') {
        size_t next_start = after + 1;
        while (next_start < n && std::isspace(static_cast<unsigned char>(line[next_start]))) {
            next_start++;
        }
        canonical_out = line.substr(0, crc_member_start) + line.substr(next_start);
        return true;
    }
    canonical_out = line.substr(0, crc_member_start) + line.substr(crc_member_end);
    return true;
}

bool extract_double(const JsonValue& v, double& out) {
    if (v.kind == JsonValue::Kind::Int || v.kind == JsonValue::Kind::Number) {
        out = v.num_val;
        return true;
    }
    if (v.kind == JsonValue::Kind::String) {
        std::string low;
        low.reserve(v.str_val.size());
        for (unsigned char c : v.str_val) {
            low.push_back(static_cast<char>(std::tolower(c)));
        }
        if (low == "nan") {
            out = std::numeric_limits<double>::quiet_NaN();
            return true;
        }
        if (low == "inf" || low == "infinity") {
            out = std::numeric_limits<double>::infinity();
            return true;
        }
        if (low == "-inf" || low == "-infinity") {
            out = -std::numeric_limits<double>::infinity();
            return true;
        }
    }
    return false;
}

bool get_double(const std::map<std::string, JsonValue>& obj, const char* key, double& out, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        err = std::string("missing_field:") + key;
        return false;
    }
    if (!extract_double(it->second, out)) {
        err = std::string("wrong_type:") + key;
        return false;
    }
    return true;
}

bool get_bool(const std::map<std::string, JsonValue>& obj, const char* key, bool& out, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        err = std::string("missing_field:") + key;
        return false;
    }
    if (it->second.kind != JsonValue::Kind::Bool) {
        err = std::string("wrong_type:") + key;
        return false;
    }
    out = it->second.bool_val;
    return true;
}

bool get_int64(const std::map<std::string, JsonValue>& obj, const char* key, int64_t& out, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        err = std::string("missing_field:") + key;
        return false;
    }
    if (it->second.kind != JsonValue::Kind::Int || !it->second.is_int) {
        err = std::string("wrong_type:") + key;
        return false;
    }
    out = it->second.int_val;
    return true;
}

bool get_dint(const std::map<std::string, JsonValue>& obj, const char* key, int32_t& out, std::string& err) {
    int64_t v = 0;
    if (!get_int64(obj, key, v, err)) {
        return false;
    }
    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
        err = std::string("int32_range:") + key;
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool get_double_array6(const std::map<std::string, JsonValue>& obj, const char* key, double out[6], std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        err = std::string("missing_field:") + key;
        return false;
    }
    if (it->second.kind != JsonValue::Kind::Array || it->second.arr_val.size() != 6) {
        err = std::string("wrong_type_or_len:") + key;
        return false;
    }
    for (size_t i = 0; i < 6; ++i) {
        if (!extract_double(it->second.arr_val[i], out[i])) {
            err = std::string("wrong_elem_type:") + key;
            return false;
        }
    }
    return true;
}

struct PlcRequest {
    int64_t seq = 0;
    double sim_time_s = 0.0;
    double fNowMono = 0.0;
    bool bBornLatched = true;
    double fPersonDistA = 0.0;
    double fPersonDistB = 0.0;
    double fPersonSpeed = 0.0;
    double fSensorStampA = 0.0;
    double fSensorStampB = 0.0;
    bool bPacketReceived = false;
    bool bHasSeq = false;
    int32_t nSeq = 0;
    int32_t nMissedHeartbeats = 0;
    double afJointPos[6]{};
    double afJointVel[6]{};
    bool bBiasFinite = false;
    bool bPropCmdFinite = false;
    bool bKinHazard = false;
    bool bKinWarning = false;
    bool bStart = false;
    bool bAck = false;
    bool bOperatorIsHuman = false;
    bool bOperatorTokenValid = false;
    int32_t nResetSeq = 0;
    bool bBypassRequest = false;

    // Stage 3 optional inputs (safe legacy defaults when omitted)
    double fStopTimeSec = 0.25;
    double fUpstreamDelaySec = 0.0;
    double fEnvelopeOverrunM = 0.0;
    double fRobotApproachSpeed = 0.0;

    bool bModeAuto = true;
    bool bModeManual = false;
    bool bModeRemote = false;
    int32_t nEnablingPos = 1;
    double fTcpSpeed = 0.0;
    double fPropTcpSpeed = 0.0;

    bool bEstopChA = true;
    bool bEstopChB = true;
    bool bProtectiveStop = false;
    bool bNormalStop = false;
    bool bMonitorStandstill = false;
    double fStandstillDriftMaxRad = 0.05;

    bool bEnableSafetyPlanes = false;
    double fTcpX = 0.0;
    double fTcpY = 0.0;
    double fTcpZ = 0.0;
    double fTcpVx = 0.0;
    double fTcpVy = 0.0;
    double fTcpVz = 0.0;
    double fPlaneNormalX = 0.0;
    double fPlaneNormalY = 0.0;
    double fPlaneNormalZ = 1.0;
    double fPlaneOffset = -10.0;
    double fPlaneMarginM = 0.0;

    bool bFsoeConnOk = true;
    int32_t nFsoeComErr = 0;
    double fFsoeWatchdogAge = 0.0;
    double fFsoeWatchdogMax = 0.1;

    // Stage 5 optional inputs (safe legacy defaults when omitted)
    bool bTestPulseEnabled = false;
    bool bTestPulseCmd = false;
    bool bTestPulseEcho = false;
    bool bAiResetRequest = false;
    bool bRequireIntentBind = false;
    int32_t nPendingIntentId = 0;
    int32_t nAckIntentId = 0;
    bool bLabEnable = false;
    bool bCommitReq = false;
    bool bResumeUncertain = false;
    bool bLiqPulseCmd = false;
    bool bLiqPulseEcho = false;
    int32_t nCommitReqId = 0;
    int32_t nCommitOutcome = 0;
    int32_t nResumeCommitId = 0;
    int32_t nHumanDisposition = 0;
    int32_t nBoundPoseEpoch = 0;
    int32_t nSeenPoseEpoch = 0;
    double fPoseShiftM = 0.0;
    double fPoseAgeSec = 0.0;
    double fAuthX = 0.0;
    double fAuthY = 0.0;
    double fAuthZ = 0.0;

    uint32_t crc32 = 0;
};

bool get_opt_double(const std::map<std::string, JsonValue>& obj, const char* key, double& out, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (!extract_double(it->second, out)) {
        err = std::string("wrong_type:") + key;
        return false;
    }
    return true;
}

bool get_opt_bool(const std::map<std::string, JsonValue>& obj, const char* key, bool& out, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (it->second.kind != JsonValue::Kind::Bool) {
        err = std::string("wrong_type:") + key;
        return false;
    }
    out = it->second.bool_val;
    return true;
}

bool get_opt_dint(const std::map<std::string, JsonValue>& obj, const char* key, int32_t& out, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (it->second.kind != JsonValue::Kind::Int || !it->second.is_int) {
        err = std::string("wrong_type:") + key;
        return false;
    }
    int64_t v = it->second.int_val;
    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
        err = std::string("int32_range:") + key;
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool is_known_request_key(const std::string& k) {
    static const char* const kAllowed[] = {
        "seq", "sim_time_s", "crc32",
        "fNowMono", "bBornLatched",
        "fPersonDistA", "fPersonDistB", "fPersonSpeed",
        "fSensorStampA", "fSensorStampB",
        "bPacketReceived", "bHasSeq", "nSeq", "nMissedHeartbeats",
        "afJointPos", "afJointVel",
        "bBiasFinite", "bPropCmdFinite", "bKinHazard", "bKinWarning",
        "bStart", "bAck", "bOperatorIsHuman", "bOperatorTokenValid",
        "nResetSeq", "bBypassRequest",
        "fStopTimeSec", "fUpstreamDelaySec", "fEnvelopeOverrunM", "fRobotApproachSpeed",
        "bModeAuto", "bModeManual", "bModeRemote", "nEnablingPos", "fTcpSpeed", "fPropTcpSpeed",
        "bEstopChA", "bEstopChB", "bProtectiveStop", "bNormalStop",
        "bMonitorStandstill", "fStandstillDriftMaxRad",
        "bEnableSafetyPlanes", "fTcpX", "fTcpY", "fTcpZ",
        "fTcpVx", "fTcpVy", "fTcpVz",
        "fPlaneNormalX", "fPlaneNormalY", "fPlaneNormalZ",
        "fPlaneOffset", "fPlaneMarginM",
        "bFsoeConnOk", "nFsoeComErr", "fFsoeWatchdogAge", "fFsoeWatchdogMax",
        "bTestPulseEnabled", "bTestPulseCmd", "bTestPulseEcho",
        "bAiResetRequest", "bRequireIntentBind", "nPendingIntentId", "nAckIntentId",
        "bLabEnable", "bCommitReq", "bResumeUncertain", "bLiqPulseCmd", "bLiqPulseEcho", "nCommitReqId", "nCommitOutcome", "nResumeCommitId", "nHumanDisposition", "nBoundPoseEpoch", "nSeenPoseEpoch", "fPoseShiftM", "fPoseAgeSec", "fAuthX", "fAuthY", "fAuthZ"
    };
    for (const char* name : kAllowed) {
        if (k == name) {
            return true;
        }
    }
    return false;
}

bool parse_plc_request(const std::map<std::string, JsonValue>& obj, PlcRequest& req, std::string& err) {
    for (const auto& kv : obj) {
        if (!is_known_request_key(kv.first)) {
            err = "unknown_field:" + kv.first;
            return false;
        }
    }
    int64_t crc64 = 0;
    if (!get_int64(obj, "seq", req.seq, err)) return false;
    if (!get_double(obj, "sim_time_s", req.sim_time_s, err)) return false;
    if (!get_int64(obj, "crc32", crc64, err)) return false;
    if (crc64 < 0 || crc64 > 0xFFFFFFFFLL) {
        err = "crc32_range";
        return false;
    }
    req.crc32 = static_cast<uint32_t>(crc64);

    if (!get_double(obj, "fNowMono", req.fNowMono, err)) return false;
    if (!get_bool(obj, "bBornLatched", req.bBornLatched, err)) return false;
    if (!get_double(obj, "fPersonDistA", req.fPersonDistA, err)) return false;
    if (!get_double(obj, "fPersonDistB", req.fPersonDistB, err)) return false;
    if (!get_double(obj, "fPersonSpeed", req.fPersonSpeed, err)) return false;
    if (!get_double(obj, "fSensorStampA", req.fSensorStampA, err)) return false;
    if (!get_double(obj, "fSensorStampB", req.fSensorStampB, err)) return false;
    if (!get_bool(obj, "bPacketReceived", req.bPacketReceived, err)) return false;
    if (!get_bool(obj, "bHasSeq", req.bHasSeq, err)) return false;
    if (!get_dint(obj, "nSeq", req.nSeq, err)) return false;
    if (!get_dint(obj, "nMissedHeartbeats", req.nMissedHeartbeats, err)) return false;
    if (!get_double_array6(obj, "afJointPos", req.afJointPos, err)) return false;
    if (!get_double_array6(obj, "afJointVel", req.afJointVel, err)) return false;
    if (!get_bool(obj, "bBiasFinite", req.bBiasFinite, err)) return false;
    if (!get_bool(obj, "bPropCmdFinite", req.bPropCmdFinite, err)) return false;
    if (!get_bool(obj, "bKinHazard", req.bKinHazard, err)) return false;
    if (!get_bool(obj, "bKinWarning", req.bKinWarning, err)) return false;
    if (!get_bool(obj, "bStart", req.bStart, err)) return false;
    if (!get_bool(obj, "bAck", req.bAck, err)) return false;
    if (!get_bool(obj, "bOperatorIsHuman", req.bOperatorIsHuman, err)) return false;
    if (!get_bool(obj, "bOperatorTokenValid", req.bOperatorTokenValid, err)) return false;
    if (!get_dint(obj, "nResetSeq", req.nResetSeq, err)) return false;
    if (!get_bool(obj, "bBypassRequest", req.bBypassRequest, err)) return false;

    if (!get_opt_double(obj, "fStopTimeSec", req.fStopTimeSec, err)) return false;
    if (!get_opt_double(obj, "fUpstreamDelaySec", req.fUpstreamDelaySec, err)) return false;
    if (!get_opt_double(obj, "fEnvelopeOverrunM", req.fEnvelopeOverrunM, err)) return false;
    if (!get_opt_double(obj, "fRobotApproachSpeed", req.fRobotApproachSpeed, err)) return false;
    if (!get_opt_bool(obj, "bModeAuto", req.bModeAuto, err)) return false;
    if (!get_opt_bool(obj, "bModeManual", req.bModeManual, err)) return false;
    if (!get_opt_bool(obj, "bModeRemote", req.bModeRemote, err)) return false;
    if (!get_opt_dint(obj, "nEnablingPos", req.nEnablingPos, err)) return false;
    if (!get_opt_double(obj, "fTcpSpeed", req.fTcpSpeed, err)) return false;
    if (!get_opt_double(obj, "fPropTcpSpeed", req.fPropTcpSpeed, err)) return false;
    if (!get_opt_bool(obj, "bEstopChA", req.bEstopChA, err)) return false;
    if (!get_opt_bool(obj, "bEstopChB", req.bEstopChB, err)) return false;
    if (!get_opt_bool(obj, "bProtectiveStop", req.bProtectiveStop, err)) return false;
    if (!get_opt_bool(obj, "bNormalStop", req.bNormalStop, err)) return false;
    if (!get_opt_bool(obj, "bMonitorStandstill", req.bMonitorStandstill, err)) return false;
    if (!get_opt_double(obj, "fStandstillDriftMaxRad", req.fStandstillDriftMaxRad, err)) return false;
    if (!get_opt_bool(obj, "bEnableSafetyPlanes", req.bEnableSafetyPlanes, err)) return false;
    if (!get_opt_double(obj, "fTcpX", req.fTcpX, err)) return false;
    if (!get_opt_double(obj, "fTcpY", req.fTcpY, err)) return false;
    if (!get_opt_double(obj, "fTcpZ", req.fTcpZ, err)) return false;
    if (!get_opt_double(obj, "fTcpVx", req.fTcpVx, err)) return false;
    if (!get_opt_double(obj, "fTcpVy", req.fTcpVy, err)) return false;
    if (!get_opt_double(obj, "fTcpVz", req.fTcpVz, err)) return false;
    if (!get_opt_double(obj, "fPlaneNormalX", req.fPlaneNormalX, err)) return false;
    if (!get_opt_double(obj, "fPlaneNormalY", req.fPlaneNormalY, err)) return false;
    if (!get_opt_double(obj, "fPlaneNormalZ", req.fPlaneNormalZ, err)) return false;
    if (!get_opt_double(obj, "fPlaneOffset", req.fPlaneOffset, err)) return false;
    if (!get_opt_double(obj, "fPlaneMarginM", req.fPlaneMarginM, err)) return false;
    if (!get_opt_bool(obj, "bFsoeConnOk", req.bFsoeConnOk, err)) return false;
    if (!get_opt_dint(obj, "nFsoeComErr", req.nFsoeComErr, err)) return false;
    if (!get_opt_double(obj, "fFsoeWatchdogAge", req.fFsoeWatchdogAge, err)) return false;
    if (!get_opt_double(obj, "fFsoeWatchdogMax", req.fFsoeWatchdogMax, err)) return false;
    if (!get_opt_bool(obj, "bTestPulseEnabled", req.bTestPulseEnabled, err)) return false;
    if (!get_opt_bool(obj, "bTestPulseCmd", req.bTestPulseCmd, err)) return false;
    if (!get_opt_bool(obj, "bTestPulseEcho", req.bTestPulseEcho, err)) return false;
    if (!get_opt_bool(obj, "bAiResetRequest", req.bAiResetRequest, err)) return false;
    if (!get_opt_bool(obj, "bRequireIntentBind", req.bRequireIntentBind, err)) return false;
    if (!get_opt_dint(obj, "nPendingIntentId", req.nPendingIntentId, err)) return false;
    if (!get_opt_dint(obj, "nAckIntentId", req.nAckIntentId, err)) return false;
    if (!get_opt_bool(obj, "bLabEnable", req.bLabEnable, err)) return false;
    if (!get_opt_bool(obj, "bCommitReq", req.bCommitReq, err)) return false;
    if (!get_opt_bool(obj, "bResumeUncertain", req.bResumeUncertain, err)) return false;
    if (!get_opt_bool(obj, "bLiqPulseCmd", req.bLiqPulseCmd, err)) return false;
    if (!get_opt_bool(obj, "bLiqPulseEcho", req.bLiqPulseEcho, err)) return false;
    if (!get_opt_dint(obj, "nCommitReqId", req.nCommitReqId, err)) return false;
    if (!get_opt_dint(obj, "nCommitOutcome", req.nCommitOutcome, err)) return false;
    if (!get_opt_dint(obj, "nResumeCommitId", req.nResumeCommitId, err)) return false;
    if (!get_opt_dint(obj, "nHumanDisposition", req.nHumanDisposition, err)) return false;
    if (!get_opt_dint(obj, "nBoundPoseEpoch", req.nBoundPoseEpoch, err)) return false;
    if (!get_opt_dint(obj, "nSeenPoseEpoch", req.nSeenPoseEpoch, err)) return false;
    if (!get_opt_double(obj, "fPoseShiftM", req.fPoseShiftM, err)) return false;
    if (!get_opt_double(obj, "fPoseAgeSec", req.fPoseAgeSec, err)) return false;
    if (!get_opt_double(obj, "fAuthX", req.fAuthX, err)) return false;
    if (!get_opt_double(obj, "fAuthY", req.fAuthY, err)) return false;
    if (!get_opt_double(obj, "fAuthZ", req.fAuthZ, err)) return false;
    return true;
}

std::string build_response_json(
    bool ok,
    const std::string& error_reason,
    int64_t seq,
    int scan_hz,
    bool bAiResetBlocked,
    bool bAutoOverspeedFault,
    bool bCommitOpen,
    bool bCommitPermit,
    bool bCommitUncertain,
    bool bDualChannelFault,
    bool bFsoeFault,
    bool bLatched,
    bool bMotionEnable,
    bool bSafetyPlaneFault,
    bool bStandstillDriftFault,
    bool bTestPulseFault,
    bool bZoneBreach,
    bool bZoneWarning,
    int32_t eState,
    double fDynamicStopDistM,
    double fDynamicWarnDistM,
    double fManualScale,
    double fPlaneSignedDistM,
    double fProtectiveDistS,
    double fSpeedScale,
    int32_t nAiResetRejectCount,
    uint32_t nFaultCode,
    int32_t nLastAcceptedIntentId,
    int32_t nLastCommitId,
    int32_t nMode,
    int32_t nRejectReason
) {
    // Keys sorted alphabetically to match Python canonical JSON format.
    std::ostringstream oss;
    oss << "{\"bAiResetBlocked\":" << (bAiResetBlocked ? "true" : "false")
        << ",\"bAutoOverspeedFault\":" << (bAutoOverspeedFault ? "true" : "false")
        << ",\"bCommitOpen\":" << (bCommitOpen ? "true" : "false")
        << ",\"bCommitPermit\":" << (bCommitPermit ? "true" : "false")
        << ",\"bCommitUncertain\":" << (bCommitUncertain ? "true" : "false")
        << ",\"bDualChannelFault\":" << (bDualChannelFault ? "true" : "false")
        << ",\"bFsoeFault\":" << (bFsoeFault ? "true" : "false")
        << ",\"bLatched\":" << (bLatched ? "true" : "false")
        << ",\"bMotionEnable\":" << (bMotionEnable ? "true" : "false")
        << ",\"bSafetyPlaneFault\":" << (bSafetyPlaneFault ? "true" : "false")
        << ",\"bStandstillDriftFault\":" << (bStandstillDriftFault ? "true" : "false")
        << ",\"bTestPulseFault\":" << (bTestPulseFault ? "true" : "false")
        << ",\"bZoneBreach\":" << (bZoneBreach ? "true" : "false")
        << ",\"bZoneWarning\":" << (bZoneWarning ? "true" : "false")
        << ",\"eState\":" << eState;
    if (!ok) {
        oss << ",\"error\":" << json_escape(error_reason);
    }
    oss << ",\"fDynamicStopDistM\":" << format_double(fDynamicStopDistM)
        << ",\"fDynamicWarnDistM\":" << format_double(fDynamicWarnDistM)
        << ",\"fManualScale\":" << format_double(fManualScale)
        << ",\"fPlaneSignedDistM\":" << format_double(fPlaneSignedDistM)
        << ",\"fProtectiveDistS\":" << format_double(fProtectiveDistS)
        << ",\"fSpeedScale\":" << format_double(fSpeedScale)
        << ",\"nAiResetRejectCount\":" << nAiResetRejectCount
        << ",\"nFaultCode\":" << nFaultCode
        << ",\"nLastAcceptedIntentId\":" << nLastAcceptedIntentId
        << ",\"nLastCommitId\":" << nLastCommitId
        << ",\"nMode\":" << nMode
        << ",\"nRejectReason\":" << nRejectReason
        << ",\"ok\":" << (ok ? "true" : "false")
        << ",\"scan_hz\":" << scan_hz
        << ",\"seq\":" << seq
        << "}";

    std::string canonical = oss.str();
    uint32_t crc = crc32_ieee(canonical.data(), canonical.size());
    std::string framed = canonical.substr(0, canonical.size() - 1);
    framed += ",\"crc32\":";
    framed += std::to_string(crc);
    framed += "}\n";
    return framed;
}

std::string build_failsafe_error_response(int64_t seq, int scan_hz, const std::string& reason) {
    return build_response_json(
        false,
        reason,
        seq,
        scan_hz,
        false,  // bAiResetBlocked
        false,  // bAutoOverspeedFault
        false,
        false,
        false,
        false,  // bDualChannelFault
        false,  // bFsoeFault
        true,   // bLatched
        false,  // bMotionEnable
        false,  // bSafetyPlaneFault
        false,  // bStandstillDriftFault
        false,  // bTestPulseFault
        false,  // bZoneBreach
        false,  // bZoneWarning
        3,      // eState: HALTED_WAIT_HUMAN
        0.73,   // fDynamicStopDistM
        1.23,   // fDynamicWarnDistM
        1.0,    // fManualScale
        10.0,   // fPlaneSignedDistM
        0.73,   // fProtectiveDistS
        0.0,    // fSpeedScale
        0,      // nAiResetRejectCount
        0,      // nFaultCode
        0,      // nLastAcceptedIntentId
        0,
        0,      // nMode: HOLD
        0       // nRejectReason
    );
}

bool send_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

int create_unix_listener(const std::string& path) {
    ::unlink(path.c_str());
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        std::perror("socket(AF_UNIX)");
        return -1;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "Unix socket path too long: %s\n", path.c_str());
        ::close(fd);
        return -1;
    }
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind(AF_UNIX)");
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 1) < 0) {
        std::perror("listen(AF_UNIX)");
        ::close(fd);
        ::unlink(path.c_str());
        return -1;
    }
    return fd;
}

int create_tcp_listener(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        std::perror("socket(AF_INET)");
        return -1;
    }
    int opt = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind(AF_INET)");
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 1) < 0) {
        std::perror("listen(AF_INET)");
        ::close(fd);
        return -1;
    }
    return fd;
}

void write_ready_file(const std::string& path) {
    if (path.empty()) return;
    std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (f) {
        std::fprintf(f, "ready pid=%ld\n", static_cast<long>(::getpid()));
        std::fclose(f);
        std::rename(tmp.c_str(), path.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    std::string unix_path;
    int tcp_port = -1;
    int born_latched_cli = 1;
    int scan_hz = 500;
    std::string ready_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--socket") {
            unix_path = need_val("--socket");
        } else if (arg == "--port") {
            const char* val = need_val("--port");
            errno = 0;
            char* endp = nullptr;
            long p = std::strtol(val, &endp, 10);
            if (errno == ERANGE || endp == val || *endp != '\0' || p <= 0 || p > 65535 ||
                std::isspace(static_cast<unsigned char>(val[0]))) {
                std::fprintf(stderr, "--port must be in 1..65535\n");
                return 2;
            }
            tcp_port = static_cast<int>(p);
        } else if (arg == "--born-latched") {
            const char* val = need_val("--born-latched");
            errno = 0;
            char* endp = nullptr;
            long bl = std::strtol(val, &endp, 10);
            if (errno == ERANGE || endp == val || *endp != '\0' || (bl != 0 && bl != 1) ||
                std::isspace(static_cast<unsigned char>(val[0]))) {
                std::fprintf(stderr, "--born-latched must be 0 or 1\n");
                return 2;
            }
            born_latched_cli = static_cast<int>(bl);
        } else if (arg == "--scan-hz") {
            const char* val = need_val("--scan-hz");
            errno = 0;
            char* endp = nullptr;
            long hz = std::strtol(val, &endp, 10);
            if (errno == ERANGE || endp == val || *endp != '\0' || hz <= 0 || hz > 1000000 ||
                std::isspace(static_cast<unsigned char>(val[0]))) {
                std::fprintf(stderr, "--scan-hz must be in 1..1000000\n");
                return 2;
            }
            scan_hz = static_cast<int>(hz);
        } else if (arg == "--ready-file") {
            ready_file = need_val("--ready-file");
        } else if (arg == "-h" || arg == "--help") {
            std::printf("Usage: %s [--socket PATH] [--port N] [--born-latched 0|1] [--scan-hz N] [--ready-file PATH]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (unix_path.empty() && tcp_port < 0) {
        std::fprintf(stderr, "Error: specify --socket PATH and/or --port N\n");
        return 2;
    }

    int unix_fd = -1;
    int tcp_fd = -1;
    if (!unix_path.empty()) {
        unix_fd = create_unix_listener(unix_path);
        if (unix_fd < 0) return 1;
    }
    if (tcp_port >= 0) {
        tcp_fd = create_tcp_listener(tcp_port);
        if (tcp_fd < 0) {
            if (unix_fd >= 0) {
                ::close(unix_fd);
                ::unlink(unix_path.c_str());
            }
            return 1;
        }
    }

    write_ready_file(ready_file);

    // Single client, single writer: accept the first client and close listeners.
    std::vector<pollfd> pfds;
    if (unix_fd >= 0) pfds.push_back(pollfd{unix_fd, POLLIN, 0});
    if (tcp_fd >= 0) pfds.push_back(pollfd{tcp_fd, POLLIN, 0});

    int client_fd = -1;
    while (client_fd < 0) {
        int rc = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            std::perror("poll");
            break;
        }
        for (const auto& p : pfds) {
            if (p.revents & POLLIN) {
                client_fd = ::accept(p.fd, nullptr, nullptr);
                if (client_fd >= 0) break;
            }
        }
    }

    if (unix_fd >= 0) ::close(unix_fd);
    if (tcp_fd >= 0) ::close(tcp_fd);

    if (client_fd < 0) {
        if (!unix_path.empty()) ::unlink(unix_path.c_str());
        return 1;
    }

    strucpp::Program_MAIN plc_main;
    int64_t expected_seq = 1;
    bool server_failsafe_latched = false;
    std::string latch_reason;

    std::string rx_buf;
    rx_buf.reserve(4096);
    bool line_overflow = false;
    bool saw_nul = false;
    char chunk[4096];
    bool should_exit = false;

    auto process_line = [&](const std::string& raw_line) {
        std::string line = raw_line;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            server_failsafe_latched = true;
            latch_reason = "empty_line";
            send_all(client_fd, build_failsafe_error_response(0, scan_hz, latch_reason));
            return;
        }

        std::map<std::string, JsonValue> obj;
        std::string parse_err;
        StrictJsonParser parser(line);
        if (!parser.parse_flat_object(obj, parse_err)) {
            server_failsafe_latched = true;
            latch_reason = "malformed_json:" + parse_err;
            send_all(client_fd, build_failsafe_error_response(0, scan_hz, latch_reason));
            return;
        }

        // Shutdown command exits cleanly with code 0.
        auto cmd_it = obj.find("cmd");
        if (cmd_it != obj.end() && obj.size() == 1 &&
            cmd_it->second.kind == JsonValue::Kind::String &&
            cmd_it->second.str_val == "shutdown") {
            should_exit = true;
            return;
        }

        if (server_failsafe_latched) {
            int64_t echo_seq = 0;
            auto seq_it = obj.find("seq");
            if (seq_it != obj.end() && seq_it->second.kind == JsonValue::Kind::Int) {
                echo_seq = seq_it->second.int_val;
            }
            send_all(client_fd, build_failsafe_error_response(echo_seq, scan_hz, "failsafe_latched:" + latch_reason));
            return;
        }

        PlcRequest req;
        std::string req_err;
        if (!parse_plc_request(obj, req, req_err)) {
            int64_t echo_seq = 0;
            auto seq_it = obj.find("seq");
            if (seq_it != obj.end() && seq_it->second.kind == JsonValue::Kind::Int) {
                echo_seq = seq_it->second.int_val;
            }
            server_failsafe_latched = true;
            latch_reason = req_err;
            send_all(client_fd, build_failsafe_error_response(echo_seq, scan_hz, latch_reason));
            return;
        }

        std::string canonical;
        if (!strip_crc32_field(line, canonical)) {
            server_failsafe_latched = true;
            latch_reason = "crc32_strip_failed";
            send_all(client_fd, build_failsafe_error_response(req.seq, scan_hz, latch_reason));
            return;
        }
        uint32_t computed_crc = crc32_ieee(canonical.data(), canonical.size());
        if (computed_crc != req.crc32) {
            server_failsafe_latched = true;
            latch_reason = "bad_crc32";
            send_all(client_fd, build_failsafe_error_response(req.seq, scan_hz, latch_reason));
            return;
        }

        if (req.seq != expected_seq) {
            server_failsafe_latched = true;
            latch_reason = "bad_seq:expected_" + std::to_string(expected_seq) + "_got_" + std::to_string(req.seq);
            send_all(client_fd, build_failsafe_error_response(req.seq, scan_hz, latch_reason));
            return;
        }
        expected_seq++;

        // Write all GVL_IO inputs (non-finite floats passed directly to ST).
        strucpp::FNOWMONO.write(req.fNowMono);
        strucpp::BBORNLATCHED.write(req.bBornLatched || (born_latched_cli != 0));
        strucpp::FPERSONDISTA.write(req.fPersonDistA);
        strucpp::FPERSONDISTB.write(req.fPersonDistB);
        strucpp::FPERSONSPEED.write(req.fPersonSpeed);
        strucpp::FSENSORSTAMPA.write(req.fSensorStampA);
        strucpp::FSENSORSTAMPB.write(req.fSensorStampB);
        strucpp::BPACKETRECEIVED.write(req.bPacketReceived);
        strucpp::BHASSEQ.write(req.bHasSeq);
        strucpp::NSEQ.write(req.nSeq);
        strucpp::NMISSEDHEARTBEATS.write(req.nMissedHeartbeats);
        strucpp::AFJOINTPOS.with_lock([&](auto* arr) {
            for (int i = 0; i < 6; ++i) arr->at(i) = req.afJointPos[i];
        });
        strucpp::AFJOINTVEL.with_lock([&](auto* arr) {
            for (int i = 0; i < 6; ++i) arr->at(i) = req.afJointVel[i];
        });
        strucpp::BBIASFINITE.write(req.bBiasFinite);
        strucpp::BPROPCMDFINITE.write(req.bPropCmdFinite);
        strucpp::BKINHAZARD.write(req.bKinHazard);
        strucpp::BKINWARNING.write(req.bKinWarning);
        strucpp::BSTART.write(req.bStart);
        strucpp::BACK.write(req.bAck);
        strucpp::BOPERATORISHUMAN.write(req.bOperatorIsHuman);
        strucpp::BOPERATORTOKENVALID.write(req.bOperatorTokenValid);
        strucpp::NRESETSEQ.write(req.nResetSeq);
        strucpp::BBYPASSREQUEST.write(req.bBypassRequest);

        strucpp::FSTOPTIMESEC.write(req.fStopTimeSec);
        strucpp::FUPSTREAMDELAYSEC.write(req.fUpstreamDelaySec);
        strucpp::FENVELOPEOVERRUNM.write(req.fEnvelopeOverrunM);
        strucpp::FROBOTAPPROACHSPEED.write(req.fRobotApproachSpeed);
        strucpp::BMODEAUTO.write(req.bModeAuto);
        strucpp::BMODEMANUAL.write(req.bModeManual);
        strucpp::BMODEREMOTE.write(req.bModeRemote);
        strucpp::NENABLINGPOS.write(req.nEnablingPos);
        strucpp::FTCPSPEED.write(req.fTcpSpeed);
        strucpp::FPROPTCPSPEED.write(req.fPropTcpSpeed);
        strucpp::BESTOPCHA.write(req.bEstopChA);
        strucpp::BESTOPCHB.write(req.bEstopChB);
        strucpp::BPROTECTIVESTOP.write(req.bProtectiveStop);
        strucpp::BNORMALSTOP.write(req.bNormalStop);
        strucpp::BMONITORSTANDSTILL.write(req.bMonitorStandstill);
        strucpp::FSTANDSTILLDRIFTMAXRAD.write(req.fStandstillDriftMaxRad);
        strucpp::BENABLESAFETYPLANES.write(req.bEnableSafetyPlanes);
        strucpp::FTCPX.write(req.fTcpX);
        strucpp::FTCPY.write(req.fTcpY);
        strucpp::FTCPZ.write(req.fTcpZ);
        strucpp::FTCPVX.write(req.fTcpVx);
        strucpp::FTCPVY.write(req.fTcpVy);
        strucpp::FTCPVZ.write(req.fTcpVz);
        strucpp::FPLANENORMALX.write(req.fPlaneNormalX);
        strucpp::FPLANENORMALY.write(req.fPlaneNormalY);
        strucpp::FPLANENORMALZ.write(req.fPlaneNormalZ);
        strucpp::FPLANEOFFSET.write(req.fPlaneOffset);
        strucpp::FPLANEMARGINM.write(req.fPlaneMarginM);
        strucpp::BFSOECONNOK.write(req.bFsoeConnOk);
        strucpp::NFSOECOMERR.write(req.nFsoeComErr);
        strucpp::FFSOEWATCHDOGAGE.write(req.fFsoeWatchdogAge);
        strucpp::FFSOEWATCHDOGMAX.write(req.fFsoeWatchdogMax);
        strucpp::BTESTPULSEENABLED.write(req.bTestPulseEnabled);
        strucpp::BTESTPULSECMD.write(req.bTestPulseCmd);
        strucpp::BTESTPULSEECHO.write(req.bTestPulseEcho);
        strucpp::BAIRESETREQUEST.write(req.bAiResetRequest);
        strucpp::BREQUIREINTENTBIND.write(req.bRequireIntentBind);
        strucpp::NPENDINGINTENTID.write(req.nPendingIntentId);
        strucpp::NACKINTENTID.write(req.nAckIntentId);
        strucpp::BLABENABLE.write(req.bLabEnable);
        strucpp::BCOMMITREQ.write(req.bCommitReq);
        strucpp::BRESUMEUNCERTAIN.write(req.bResumeUncertain);
        strucpp::BLIQPULSECMD.write(req.bLiqPulseCmd);
        strucpp::BLIQPULSEECHO.write(req.bLiqPulseEcho);
        strucpp::NCOMMITREQID.write(req.nCommitReqId);
        strucpp::NCOMMITOUTCOME.write(req.nCommitOutcome);
        strucpp::NRESUMECOMMITID.write(req.nResumeCommitId);
        strucpp::NHUMANDISPOSITION.write(req.nHumanDisposition);
        strucpp::NBOUNDPOSEEPOCH.write(req.nBoundPoseEpoch);
        strucpp::NSEENPOSEEPOCH.write(req.nSeenPoseEpoch);
        strucpp::FPOSESHIFTM.write(req.fPoseShiftM);
        strucpp::FPOSEAGESEC.write(req.fPoseAgeSec);
        strucpp::FAUTHX.write(req.fAuthX);
        strucpp::FAUTHY.write(req.fAuthY);
        strucpp::FAUTHZ.write(req.fAuthZ);

        // Exactly one MAIN scan per accepted request.
        plc_main.run();

        std::string resp = build_response_json(
            true,
            "",
            req.seq,
            scan_hz,
            static_cast<bool>(strucpp::BAIRESETBLOCKED.read()),
            static_cast<bool>(strucpp::BAUTOOVERSPEEDFAULT.read()),
            static_cast<bool>(strucpp::BCOMMITOPEN.read()),
            static_cast<bool>(strucpp::BCOMMITPERMIT.read()),
            static_cast<bool>(strucpp::BCOMMITUNCERTAIN.read()),
            static_cast<bool>(strucpp::BDUALCHANNELFAULT.read()),
            static_cast<bool>(strucpp::BFSOEFAULT.read()),
            static_cast<bool>(strucpp::BLATCHED.read()),
            static_cast<bool>(strucpp::BMOTIONENABLE.read()),
            static_cast<bool>(strucpp::BSAFETYPLANEFAULT.read()),
            static_cast<bool>(strucpp::BSTANDSTILLDRIFTFAULT.read()),
            static_cast<bool>(strucpp::BTESTPULSEFAULT.read()),
            static_cast<bool>(strucpp::BZONEBREACH.read()),
            static_cast<bool>(strucpp::BZONEWARNING.read()),
            static_cast<int32_t>(strucpp::ESTATE.read()),
            static_cast<double>(strucpp::FDYNAMICSTOPDISTM.read()),
            static_cast<double>(strucpp::FDYNAMICWARNDISTM.read()),
            static_cast<double>(strucpp::FMANUALSCALE.read()),
            static_cast<double>(strucpp::FPLANESIGNEDDISTM.read()),
            static_cast<double>(strucpp::FPROTECTIVEDISTS.read()),
            static_cast<double>(strucpp::FSPEEDSCALE.read()),
            static_cast<int32_t>(strucpp::NAIRESETREJECTCOUNT.read()),
            static_cast<uint32_t>(strucpp::NFAULTCODE.read()),
            static_cast<int32_t>(strucpp::NLASTACCEPTEDINTENTID.read()),
            static_cast<int32_t>(strucpp::NLASTCOMMITID.read()),
            static_cast<int32_t>(strucpp::NMODE.read()),
            static_cast<int32_t>(strucpp::NREJECTREASON.read())
        );
        send_all(client_fd, resp);
    };

    while (!should_exit) {
        ssize_t n = ::recv(client_fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) {
            if (saw_nul) {
                server_failsafe_latched = true;
                latch_reason = "embedded_nul";
                send_all(client_fd, build_failsafe_error_response(0, scan_hz, latch_reason));
            } else if (line_overflow) {
                server_failsafe_latched = true;
                latch_reason = "line_too_long";
                send_all(client_fd, build_failsafe_error_response(0, scan_hz, latch_reason));
            } else if (!rx_buf.empty()) {
                server_failsafe_latched = true;
                latch_reason = "truncated_json_eof";
                send_all(client_fd, build_failsafe_error_response(0, scan_hz, latch_reason));
            }
            break;
        }
        for (ssize_t i = 0; i < n && !should_exit; ++i) {
            char c = chunk[i];
            if (c == '\0') {
                saw_nul = true;
                rx_buf.clear();
                continue;
            }
            if (c == '\n') {
                if (saw_nul) {
                    server_failsafe_latched = true;
                    latch_reason = "embedded_nul";
                    send_all(client_fd, build_failsafe_error_response(0, scan_hz, latch_reason));
                    saw_nul = false;
                    line_overflow = false;
                    rx_buf.clear();
                } else if (line_overflow) {
                    server_failsafe_latched = true;
                    latch_reason = "line_too_long";
                    send_all(client_fd, build_failsafe_error_response(0, scan_hz, latch_reason));
                    line_overflow = false;
                    rx_buf.clear();
                } else {
                    process_line(rx_buf);
                    rx_buf.clear();
                }
            } else if (!saw_nul && !line_overflow) {
                if (rx_buf.size() >= kMaxLineBytes) {
                    line_overflow = true;
                    rx_buf.clear();
                } else {
                    rx_buf.push_back(c);
                }
            }
        }
    }

    ::close(client_fd);
    if (!unix_path.empty()) {
        ::unlink(unix_path.c_str());
    }
    return 0;
}
