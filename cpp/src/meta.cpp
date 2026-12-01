#include "aethertts/meta.h"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace aethertts {
namespace {

struct JsonVal {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JsonVal> arr;
  std::unordered_map<std::string, JsonVal> obj;

  bool has(const std::string& k) const {
    return type == kObj && obj.find(k) != obj.end();
  }
  const JsonVal& at(const std::string& k) const {
    auto it = obj.find(k);
    if (it == obj.end()) {
      throw std::runtime_error("Missing key in onnx_meta.json: " + k);
    }
    return it->second;
  }
  int32_t as_i32() const { return static_cast<int32_t>(num); }
  float as_f32() const { return static_cast<float>(num); }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : s_(src) {}

  JsonVal Parse() {
    SkipWs();
    JsonVal v = ParseValue();
    SkipWs();
    return v;
  }

 private:
  void SkipWs() {
    while (pos_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
  }

  char Peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

  void Expect(char c) {
    SkipWs();
    if (pos_ >= s_.size() || s_[pos_] != c) {
      throw std::runtime_error(std::string("JSON parse error: expected '") + c +
                               "' at offset " + std::to_string(pos_));
    }
    ++pos_;
  }

  JsonVal ParseValue() {
    SkipWs();
    char c = Peek();
    if (c == '{') return ParseObj();
    if (c == '[') return ParseArr();
    if (c == '"') {
      JsonVal v;
      v.type = JsonVal::kStr;
      v.str = ParseString();
      return v;
    }
    if (c == 't' || c == 'f') {
      JsonVal v;
      v.type = JsonVal::kBool;
      if (s_.compare(pos_, 4, "true") == 0) {
        v.b = true;
        pos_ += 4;
        return v;
      }
      if (s_.compare(pos_, 5, "false") == 0) {
        v.b = false;
        pos_ += 5;
        return v;
      }
      throw std::runtime_error("JSON parse error: invalid boolean");
    }
    if (c == 'n') {
      if (s_.compare(pos_, 4, "null") == 0) {
        pos_ += 4;
        return JsonVal{};
      }
      throw std::runtime_error("JSON parse error: invalid null");
    }
    return ParseNumber();
  }

  std::string ParseString() {
    Expect('"');
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::runtime_error("Unterminated escape");
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > s_.size())
              throw std::runtime_error("Invalid \\u escape");
            unsigned int cp = std::stoul(s_.substr(pos_, 4), nullptr, 16);
            pos_ += 4;
            if (cp < 0x80) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonVal ParseNumber() {
    SkipWs();
    const char* start = s_.c_str() + pos_;
    char* end = nullptr;
    double val = std::strtod(start, &end);
    if (end == start) {
      throw std::runtime_error("JSON parse error: expected number at offset " +
                               std::to_string(pos_));
    }
    pos_ = static_cast<size_t>(end - s_.c_str());
    JsonVal v;
    v.type = JsonVal::kNum;
    v.num = val;
    return v;
  }

  JsonVal ParseArr() {
    Expect('[');
    JsonVal v;
    v.type = JsonVal::kArr;
    SkipWs();
    if (Peek() == ']') {
      ++pos_;
      return v;
    }
    while (true) {
      v.arr.push_back(ParseValue());
      SkipWs();
      if (Peek() == ',') {
        ++pos_;
        continue;
      }
      Expect(']');
      break;
    }
    return v;
  }

  JsonVal ParseObj() {
    Expect('{');
    JsonVal v;
    v.type = JsonVal::kObj;
    SkipWs();
    if (Peek() == '}') {
      ++pos_;
      return v;
    }
    while (true) {
      SkipWs();
      std::string k = ParseString();
      Expect(':');
      v.obj[std::move(k)] = ParseValue();
      SkipWs();
      if (Peek() == ',') {
        ++pos_;
        continue;
      }
      Expect('}');
      break;
    }
    return v;
  }

  std::string s_;
  size_t pos_ = 0;
};

std::vector<int32_t> ToI32Vec(const JsonVal& v) {
  std::vector<int32_t> out;
  out.reserve(v.arr.size());
  for (const auto& x : v.arr) out.push_back(x.as_i32());
  return out;
}

}  // namespace

ModelMeta LoadModelMeta(const std::string& meta_json_path) {
  std::ifstream ifs(meta_json_path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open onnx_meta.json: " +
                             meta_json_path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  JsonParser parser(oss.str());
  JsonVal root = parser.Parse();

  ModelMeta m;
  if (root.has("language") && root.at("language").type == JsonVal::kStr &&
      !root.at("language").str.empty()) {
    m.language = root.at("language").str;
  }
  if (root.has("default_speed") && root.at("default_speed").type == JsonVal::kNum) {
    float ds = root.at("default_speed").as_f32();
    if (ds > 0.0f) m.default_speed = ds;
  }
  m.sample_rate = root.at("sample_rate").as_i32();
  m.n_fft = root.at("n_fft").as_i32();
  m.hop_length = root.at("hop_length").as_i32();
  m.n_mels = root.at("n_mels").as_i32();

  const auto& mm = root.at("mel_mean").arr;
  m.mel_mean.reserve(mm.size());
  for (const auto& x : mm) m.mel_mean.push_back(x.as_f32());

  const auto& vc = root.at("vocab").arr;
  m.vocab.reserve(vc.size());
  for (const auto& x : vc) m.vocab.push_back(x.str);

  const auto& st = root.at("streaming");
  const auto& ac = st.at("acoustic");
  m.acoustic.d_model = ac.at("d_model").as_i32();
  m.acoustic.chunk_size = ac.at("chunk_size").as_i32();
  m.acoustic.lookahead = ac.at("lookahead").as_i32();
  m.acoustic.first_lookahead = m.acoustic.lookahead;
  if (ac.has("first_lookahead") && ac.at("first_lookahead").type == JsonVal::kNum) {
    int32_t fla = ac.at("first_lookahead").as_i32();
    if (fla >= 1 && fla <= m.acoustic.lookahead) {
      m.acoustic.first_lookahead = fla;
    }
  }
  m.acoustic.n_layers = ac.at("n_layers").as_i32();
  m.acoustic.n_heads = ac.at("n_heads").as_i32();
  m.acoustic.head_dim = ac.at("head_dim").as_i32();
  m.acoustic.window_size = ac.at("window_size").as_i32();
  m.acoustic.conv_pad = ac.at("conv_pad").as_i32();
  m.acoustic.dur_pads = ToI32Vec(ac.at("dur_pads"));
  m.acoustic.frame_pre_k_left = ac.at("frame_pre_k_left").as_i32();
  m.acoustic.frame_pre_lookahead = ac.at("frame_pre_lookahead").as_i32();
  m.acoustic.f0_pads = ToI32Vec(ac.at("f0_pads"));
  m.acoustic.energy_pads = ToI32Vec(ac.at("energy_pads"));
  m.acoustic.fdec_pads = ToI32Vec(ac.at("fdec_pads"));

  if (st.has("vocoder") && st.at("vocoder").type == JsonVal::kObj) {
    const auto& v = st.at("vocoder");
    m.has_vocoder = true;
    m.vocoder.dim = v.at("dim").as_i32();
    m.vocoder.k_left = v.at("k_left").as_i32();
    m.vocoder.lookahead = v.at("lookahead").as_i32();
    m.vocoder.harm_conv1_pad = v.at("harm_conv1_pad").as_i32();
    m.vocoder.harm_conv2_pad = v.at("harm_conv2_pad").as_i32();
    m.vocoder.block_pads = ToI32Vec(v.at("block_pads"));
    m.vocoder.stream_mel_first_chunk = v.at("stream_mel_first_chunk").as_i32();
    m.vocoder.stream_mel_chunk = v.at("stream_mel_chunk").as_i32();
  }

  if (root.has("quantization") && root.at("quantization").type == JsonVal::kObj) {
    const auto& q = root.at("quantization");
    if (q.has("scheme") && q.at("scheme").type == JsonVal::kStr) {
      m.quantization.scheme = q.at("scheme").str;
    }
    if (q.has("qad") && q.at("qad").type == JsonVal::kBool) {
      m.quantization.qad = q.at("qad").b;
    }
    if (q.has("weight_type") && q.at("weight_type").type == JsonVal::kStr) {
      m.quantization.weight_type = q.at("weight_type").str;
    }
    if (q.has("activation_type") && q.at("activation_type").type == JsonVal::kStr) {
      m.quantization.activation_type = q.at("activation_type").str;
    }
    if (q.has("suffix") && q.at("suffix").type == JsonVal::kStr) {
      m.quantization.suffix = q.at("suffix").str;
    }
  }
  return m;
}

}  // namespace aethertts
