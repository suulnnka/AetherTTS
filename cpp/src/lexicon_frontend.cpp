#include "aethertts/lexicon_frontend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace aethertts {
namespace {

const std::vector<std::string> kZhInitialsDesc = {
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g",
    "k",  "h",  "j",  "q", "x", "r", "z", "c", "s", "y", "w",
};

const std::unordered_map<std::string, std::string> kYRestore = {
    {"u", "v"},     {"ue", "ve"},   {"uan", "van"}, {"un", "vn"},
    {"a", "ia"},    {"e", "ie"},    {"ao", "iao"},  {"ou", "iou"},
    {"an", "ian"},  {"ang", "iang"}, {"ong", "iong"},
};

const std::unordered_map<std::string, std::string> kWRestore = {
    {"a", "ua"},    {"o", "uo"},    {"ai", "uai"},  {"ei", "uei"},
    {"an", "uan"},  {"en", "uen"},  {"ang", "uang"}, {"eng", "ueng"},
};

const std::unordered_map<std::string, std::string> kAbbrevRestore = {
    {"iu", "iou"}, {"ui", "uei"}, {"un", "uen"},
};

const std::unordered_map<std::string, std::pair<std::string, std::string>>
    kNasalSylMap = {
        {"hm", {"h", "en"}},  {"hng", {"h", "eng"}}, {"m", {"m", "u"}},
        {"n", {"n", "en"}},   {"ng", {"n", "eng"}},
};

const std::unordered_set<char32_t> kEncliticParticles = {
    U'的', U'地', U'得', U'了', U'着', U'过', U'们',
};

const std::unordered_set<std::string> kNonErhuaWords = {
    "儿童",   "儿子",   "儿女",   "儿科",   "儿歌",   "儿媳",   "儿孙",
    "儿戏",   "儿时",   "儿茶",   "而且",   "而后",   "而是",   "而今",
    "而已",   "耳朵",   "耳垂",   "耳机",   "耳光",   "耳目",   "女儿",
    "孤儿",   "婴儿",   "幼儿",   "少儿",   "新生儿", "胎儿",   "产儿",
    "健儿",   "宠儿",   "男儿",   "小儿",   "育儿",   "托儿",   "哈尔滨",
    "首尔",   "尼泊尔", "华尔街", "诺贝尔", "高尔夫", "马尔代夫", "阿尔法",
    "爱尔兰", "威尔士", "墨尔本", "荷尔蒙", "达尔文",
};

const std::unordered_set<char32_t> kDigitsZh = {
    U'零', U'一', U'二', U'三', U'四', U'五', U'六', U'七',
    U'八', U'九', U'十', U'百', U'千', U'万', U'亿',
};

const std::unordered_set<char32_t> kYiKeepPrev = {
    U'第', U'唯', U'统', U'初', U'十', U'零',
};

const std::unordered_set<char32_t> kYiKeepNext = {
    U'月', U'号', U'楼', U'班', U'路', U'年',
};

const std::unordered_set<char32_t> kYiDigitExempt = {
    U'一', U'般', U'起', U'直', U'定', U'下',
    U'样', U'切', U'致', U'共', U'点', U'会',
};

const char* kZhDigitsUtf8[10] = {
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九",
};

const char* kEnOnes[20] = {
    "zero",     "one",      "two",      "three",    "four",
    "five",     "six",      "seven",    "eight",    "nine",
    "ten",      "eleven",   "twelve",   "thirteen", "fourteen",
    "fifteen",  "sixteen",  "seventeen","eighteen", "nineteen",
};

const char* kEnTens[10] = {
    "",      "",      "twenty", "thirty", "forty",
    "fifty", "sixty", "seventy","eighty", "ninety",
};

std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  char back = dir.back();
  if (back == '/' || back == '\\') return dir + name;
  return dir + "/" + name;
}

bool IsPuncChar(char32_t cp) {
  return cp == U',' || cp == U'.' || cp == U'?' || cp == U'!' || cp == U';' ||
         cp == U':';
}

bool IsAsciiAlpha(char32_t cp) {
  return (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
}

bool IsAsciiDigit(char32_t cp) { return cp >= U'0' && cp <= U'9'; }

std::string IntToEn(uint64_t n) {
  if (n == 0) return "zero";
  if (n >= 1000000000000ULL) {
    std::string s = std::to_string(n);
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
      if (i > 0) out.push_back(' ');
      out += kEnOnes[s[i] - '0'];
    }
    return out;
  }
  auto three = [](uint64_t v) -> std::string {
    std::string res;
    if (v >= 100) {
      res += kEnOnes[v / 100];
      res += " hundred";
      v %= 100;
      if (v > 0) res.push_back(' ');
    }
    if (v >= 20) {
      res += kEnTens[v / 10];
      if (v % 10 != 0) {
        res.push_back(' ');
        res += kEnOnes[v % 10];
      }
    } else if (v > 0) {
      res += kEnOnes[v];
    }
    return res;
  };
  const char* scales[4] = {"", " thousand", " million", " billion"};
  std::vector<std::string> parts;
  for (int i = 0; i < 4; ++i) {
    uint64_t v = n % 1000;
    n /= 1000;
    if (v > 0) parts.push_back(three(v) + scales[i]);
  }
  std::string out;
  for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
    if (!out.empty()) out.push_back(' ');
    out += *it;
  }
  return out;
}

std::string NumToZhRecursive(const std::string& num_str) {
  if (num_str.empty()) return "";
  auto dot = num_str.find('.');
  if (dot != std::string::npos) {
    std::string int_p = num_str.substr(0, dot);
    std::string dec_p = num_str.substr(dot + 1);
    std::string out = NumToZhRecursive(int_p.empty() ? "0" : int_p) + "点";
    for (char c : dec_p) {
      if (c >= '0' && c <= '9') out += kZhDigitsUtf8[c - '0'];
    }
    return out;
  }
  if (num_str.size() > 9) {
    std::string out;
    for (char c : num_str) {
      if (c >= '0' && c <= '9') out += kZhDigitsUtf8[c - '0'];
    }
    return out;
  }
  uint64_t n = 0;
  for (char c : num_str) {
    if (c >= '0' && c <= '9') n = n * 10 + static_cast<uint64_t>(c - '0');
  }
  if (num_str.size() == 4 && n >= 1900 && n <= 2099) {
    std::string out;
    for (char c : num_str) out += kZhDigitsUtf8[c - '0'];
    return out;
  }
  if (n == 0) return "零";
  if (n < 10) return kZhDigitsUtf8[n];
  if (n < 20) {
    return std::string("十") + (n == 10 ? "" : kZhDigitsUtf8[n % 10]);
  }
  if (n < 100) {
    return std::string(kZhDigitsUtf8[n / 10]) + "十" +
           (n % 10 == 0 ? "" : kZhDigitsUtf8[n % 10]);
  }
  if (n < 1000) {
    uint64_t rem = n % 100;
    std::string head = std::string(kZhDigitsUtf8[n / 100]) + "百";
    if (rem == 0) return head;
    if (rem < 10) return head + "零" + kZhDigitsUtf8[rem];
    return head + kZhDigitsUtf8[rem / 10] + "十" +
           (rem % 10 == 0 ? "" : kZhDigitsUtf8[rem % 10]);
  }
  std::string out;
  for (char c : num_str) {
    if (c >= '0' && c <= '9') out += kZhDigitsUtf8[c - '0'];
  }
  return out;
}

// Extract complete UTF-8 prefix from s, storing any trailing incomplete multi-byte
// sequence into carry.
std::vector<char32_t> DecodeUtf8Streaming(const std::string& input,
                                          std::string& carry) {
  std::string buf = carry + input;
  carry.clear();
  std::vector<char32_t> out;
  size_t i = 0;
  const size_t n = buf.size();
  while (i < n) {
    unsigned char c = static_cast<unsigned char>(buf[i]);
    if (c < 0x80) {
      out.push_back(static_cast<char32_t>(c));
      ++i;
    } else if ((c & 0xE0) == 0xC0) {
      if (i + 2 > n) {
        carry = buf.substr(i);
        break;
      }
      char32_t cp = ((c & 0x1F) << 6) |
                    (static_cast<unsigned char>(buf[i + 1]) & 0x3F);
      out.push_back(cp);
      i += 2;
    } else if ((c & 0xF0) == 0xE0) {
      if (i + 3 > n) {
        carry = buf.substr(i);
        break;
      }
      char32_t cp = ((c & 0x0F) << 12) |
                    ((static_cast<unsigned char>(buf[i + 1]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(buf[i + 2]) & 0x3F);
      out.push_back(cp);
      i += 3;
    } else if ((c & 0xF8) == 0xF0) {
      if (i + 4 > n) {
        carry = buf.substr(i);
        break;
      }
      char32_t cp = ((c & 0x07) << 18) |
                    ((static_cast<unsigned char>(buf[i + 1]) & 0x3F) << 12) |
                    ((static_cast<unsigned char>(buf[i + 2]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(buf[i + 3]) & 0x3F);
      out.push_back(cp);
      i += 4;
    } else {
      // Invalid leading byte; skip safely
      ++i;
    }
  }
  return out;
}

}  // namespace

// ============================================================================
// LexiconFrontend
// ============================================================================

std::vector<char32_t> LexiconFrontend::DecodeUtf8(const std::string& s) {
  std::string carry;
  return DecodeUtf8Streaming(s, carry);
}

std::string LexiconFrontend::EncodeUtf8Char(char32_t cp) {
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

std::string LexiconFrontend::EncodeUtf8(const std::vector<char32_t>& cps) {
  std::string out;
  out.reserve(cps.size() * 3);
  for (char32_t cp : cps) out += EncodeUtf8Char(cp);
  return out;
}

bool LexiconFrontend::IsCjk(char32_t cp) {
  return cp >= 0x4E00 && cp <= 0x9FFF;
}

char32_t LexiconFrontend::NormalizeChar(char32_t cp) {
  // Full-width ASCII (FF01..FF5E) -> ASCII (21..7E)
  if (cp >= 0xFF01 && cp <= 0xFF5E) {
    cp = cp - 0xFEE0;
  }
  if (cp == 0x3000) return U' ';
  switch (cp) {
    case U'，': return U',';
    case U'。': return U'.';
    case U'？': return U'?';
    case U'！': return U'!';
    case U'；': return U';';
    case U'：': return U':';
    case U'、': return U',';
    case U'—': return U',';
    case U'…': return U'.';
    default: return cp;
  }
}

void LexiconFrontend::Load(const std::vector<std::string>& vocab,
                           const std::string& lexicon_dir,
                           const std::string& default_lang) {
  tok2id_.clear();
  for (size_t i = 0; i < vocab.size(); ++i) {
    tok2id_[vocab[i]] = static_cast<int64_t>(i);
  }
  pad_id_ = TokenId("<pad>");
  bos_id_ = TokenId("<bos>");
  eos_id_ = TokenId("<eos>");
  unk_id_ = TokenId("<unk>");
  default_lang_.clear();
  for (char c : default_lang) {
    default_lang_.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (default_lang_.empty()) default_lang_ = "bilingual";

  zh_char_py_.clear();
  zh_char_freq_.clear();
  zh_words_.clear();
  zh_prefixes_.clear();
  en_words_.clear();
  max_word_len_ = 2;

  double total_freq = 0.0;
  bool has_zh_chars = false;
  bool has_zh_words = false;
  bool has_en = false;

  // 1. Load zh_chars.tsv: char\tfreq\tpinyin (optional if English-only model)
  {
    std::string path = JoinPath(lexicon_dir, "zh_chars.tsv");
    std::ifstream ifs(path);
    if (ifs.is_open()) {
      has_zh_chars = true;
      std::string line;
      while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        auto t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        auto cps = DecodeUtf8(line.substr(0, t1));
        if (cps.size() != 1) continue;
        int32_t fr = std::max(1, std::stoi(line.substr(t1 + 1, t2 - t1 - 1)));
        std::string py = line.substr(t2 + 1);
        zh_char_py_[cps[0]] = py;
        zh_char_freq_[cps[0]] = fr;
        total_freq += static_cast<double>(fr);
      }
    }
  }

  // 2. Load zh_words.tsv: word\tfreq[\tpy1 py2 ...] (optional if English-only model)
  {
    std::string path = JoinPath(lexicon_dir, "zh_words.tsv");
    std::ifstream ifs(path);
    if (ifs.is_open()) {
      has_zh_words = true;
      std::string line;
      while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        std::string w = line.substr(0, t1);
        auto t2 = line.find('\t', t1 + 1);
        int32_t fr = 1;
        WordEntry entry;
        if (t2 == std::string::npos) {
          fr = std::max(1, std::stoi(line.substr(t1 + 1)));
        } else {
          fr = std::max(1, std::stoi(line.substr(t1 + 1, t2 - t1 - 1)));
          std::istringstream iss(line.substr(t2 + 1));
          std::string p;
          while (iss >> p) entry.override_pinyin.push_back(p);
        }
        entry.freq = fr;
        total_freq += static_cast<double>(fr);

        auto cps = DecodeUtf8(w);
        if (cps.size() > max_word_len_) max_word_len_ = cps.size();
        std::string pref;
        for (size_t k = 0; k < cps.size(); ++k) {
          pref += EncodeUtf8Char(cps[k]);
          zh_prefixes_.insert(pref);
        }
        zh_words_[std::move(w)] = std::move(entry);
      }
    }
  }

  log_total_freq_ = std::log(std::max(total_freq, 1.0));

  // 3. Load en_words.tsv (optional for Chinese-only model; required if ZH lexicons absent)
  {
    std::string path = JoinPath(lexicon_dir, "en_words.tsv");
    std::ifstream ifs(path);
    if (ifs.is_open()) {
      has_en = true;
      std::string line;
      while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        std::string w = line.substr(0, t1);
        std::istringstream iss(line.substr(t1 + 1));
        std::vector<std::string> phs;
        std::string p;
        while (iss >> p) phs.push_back(p);
        if (!phs.empty()) en_words_[std::move(w)] = std::move(phs);
      }
    }
  }

  bool has_zh = has_zh_chars && has_zh_words;
  if (!has_zh && !has_en) {
    throw std::runtime_error(
        "Failed to open Chinese (zh_chars.tsv/zh_words.tsv) or English (en_words.tsv) lexicon in: " +
        lexicon_dir);
  }
  if (default_lang_ == "bilingual" || default_lang_ == "auto") {
    if (has_en && !has_zh) {
      default_lang_ = "en";
    } else if (has_zh && !has_en) {
      default_lang_ = "zh";
    } else {
      default_lang_ = "bilingual";
    }
  }
}

int64_t LexiconFrontend::TokenId(const std::string& tok) const {
  auto it = tok2id_.find(tok);
  return it != tok2id_.end() ? it->second : unk_id_;
}

std::vector<std::pair<size_t, size_t>> LexiconFrontend::SegmentZh(
    const std::vector<char32_t>& chars) const {
  const size_t n = chars.size();
  std::vector<std::pair<size_t, size_t>> spans;
  if (n == 0) return spans;

  // Build DAG and run jieba-equivalent backward DP maximizing sum(log(freq/total)).
  std::vector<double> dp(n + 1, -std::numeric_limits<double>::infinity());
  std::vector<size_t> next_idx(n, n);
  dp[n] = 0.0;

  for (size_t idx = n; idx-- > 0;) {
    // Always allow single-char step
    auto it_ch = zh_char_freq_.find(chars[idx]);
    double ch_fr = (it_ch != zh_char_freq_.end()) ? static_cast<double>(it_ch->second) : 1.0;
    double best = std::log(ch_fr) - log_total_freq_ + dp[idx + 1];
    size_t best_end = idx + 1;

    std::string cand = EncodeUtf8Char(chars[idx]);
    const size_t lim = std::min(n, idx + max_word_len_);
    for (size_t j = idx + 1; j < lim; ++j) {
      cand += EncodeUtf8Char(chars[j]);
      if (zh_prefixes_.find(cand) == zh_prefixes_.end()) break;
      auto it_w = zh_words_.find(cand);
      if (it_w != zh_words_.end()) {
        double score =
            std::log(static_cast<double>(it_w->second.freq)) - log_total_freq_ +
            dp[j + 1];
        if (score > best) {
          best = score;
          best_end = j + 1;
        }
      }
    }
    dp[idx] = best;
    next_idx[idx] = best_end;
  }

  size_t cur = 0;
  while (cur < n) {
    size_t nxt = next_idx[cur];
    if (nxt <= cur) nxt = cur + 1;
    spans.emplace_back(cur, nxt);
    cur = nxt;
  }
  return spans;
}

void LexiconFrontend::SplitZhSyllable(const std::string& syl_raw,
                                      std::vector<std::string>& out) const {
  out.clear();
  std::string syl;
  syl.reserve(syl_raw.size());
  for (size_t i = 0; i < syl_raw.size(); ++i) {
    unsigned char c = static_cast<unsigned char>(syl_raw[i]);
    if (std::isspace(c)) continue;
    syl.push_back(static_cast<char>(std::tolower(c)));
  }
  // Replace u: with v if present
  size_t pos = 0;
  while ((pos = syl.find("u:", pos)) != std::string::npos) {
    syl.replace(pos, 2, "v");
  }
  if (syl.empty()) return;

  char tone = '5';
  std::string body = syl;
  char last = syl.back();
  if (last >= '1' && last <= '5') {
    tone = last;
    body.pop_back();
  }
  if (body.empty()) return;

  auto it_nasal = kNasalSylMap.find(body);
  if (it_nasal != kNasalSylMap.end()) {
    out.push_back("zh_" + it_nasal->second.first);
    out.push_back("zh_" + it_nasal->second.second + tone);
    return;
  }

  bool has_erhua = false;
  if (body.size() > 1 && body.back() == 'r' && body != "er") {
    has_erhua = true;
    body.pop_back();
  }
  if (body == "er") {
    out.push_back(std::string("zh_er") + tone);
    return;
  }

  std::string ini;
  for (const auto& cand : kZhInitialsDesc) {
    if (body.size() > cand.size() &&
        body.compare(0, cand.size(), cand) == 0) {
      ini = cand;
      body = body.substr(cand.size());
      break;
    }
  }

  if (body == "i") {
    if (ini == "z" || ini == "c" || ini == "s") {
      body = "ii";
    } else if (ini == "zh" || ini == "ch" || ini == "sh" || ini == "r") {
      body = "iii";
    }
  } else if (ini == "y") {
    auto it = kYRestore.find(body);
    if (it != kYRestore.end()) body = it->second;
  } else if (ini == "w") {
    auto it = kWRestore.find(body);
    if (it != kWRestore.end()) body = it->second;
  } else if (ini == "j" || ini == "q" || ini == "x") {
    if (body == "u") body = "v";
    else if (body == "ue") body = "ve";
    else if (body == "uan") body = "van";
    else if (body == "un") body = "vn";
  } else if ((ini == "n" || ini == "l") && body == "ue") {
    body = "ve";
  } else {
    auto it = kAbbrevRestore.find(body);
    if (it != kAbbrevRestore.end()) body = it->second;
  }

  if (!ini.empty()) out.push_back("zh_" + ini);
  out.push_back("zh_" + body + tone);
  if (has_erhua) out.push_back("zh_er_coda");
}

bool LexiconFrontend::IsLexicalNonErhua(const std::vector<char32_t>& chars,
                                        size_t idx) const {
  if (idx == 0 || chars[idx] != U'儿') return true;
  const size_t n = chars.size();
  for (size_t wlen : {size_t{3}, size_t{2}}) {
    if (n < wlen) continue;
    size_t st_lo = (idx + 1 >= wlen) ? (idx + 1 - wlen) : 0;
    size_t st_hi = std::min(n - wlen, idx);
    for (size_t st = st_lo; st <= st_hi; ++st) {
      std::string sub;
      for (size_t k = st; k < st + wlen; ++k) sub += EncodeUtf8Char(chars[k]);
      if (kNonErhuaWords.find(sub) != kNonErhuaWords.end()) return true;
    }
  }
  return false;
}

std::vector<LexiconFrontend::SyllableUnit> LexiconFrontend::ZhSpanToUnits(
    const std::vector<char32_t>& chars,
    int64_t first_bound) const {
  const size_t n = chars.size();
  std::vector<SyllableUnit> units;
  if (n == 0) return units;

  // 1. Segment Chinese span with DAG DP
  auto segs = SegmentZh(chars);

  // 2. Assign raw pinyin per character using phrase overrides + char defaults
  std::vector<std::string> raw_pys(n);
  for (const auto& seg : segs) {
    size_t s0 = seg.first, s1 = seg.second;
    bool filled = false;
    if (s1 - s0 >= 2) {
      std::string w;
      for (size_t k = s0; k < s1; ++k) w += EncodeUtf8Char(chars[k]);
      auto it = zh_words_.find(w);
      if (it != zh_words_.end() && it->second.override_pinyin.size() == (s1 - s0)) {
        for (size_t k = 0; k < s1 - s0; ++k) {
          raw_pys[s0 + k] = it->second.override_pinyin[k];
        }
        filled = true;
      }
    }
    if (!filled) {
      for (size_t k = s0; k < s1; ++k) {
        auto it = zh_char_py_.find(chars[k]);
        raw_pys[k] = (it != zh_char_py_.end()) ? it->second : "";
      }
    }
  }

  // 3. Merge erhua ('儿') and track char_start..char_end for each syllable
  struct MergedSyl {
    size_t c_start = 0;
    size_t c_end = 0;
    std::vector<char32_t> cps;
    std::string py;
  };
  std::vector<MergedSyl> ms;
  ms.reserve(n);
  for (size_t i = 0; i < n;) {
    const std::string& py = raw_pys[i];
    if (i + 1 < n && chars[i + 1] == U'儿' &&
        (raw_pys[i + 1] == "er2" || raw_pys[i + 1] == "er5") &&
        py.rfind("er", 0) != 0 && !IsLexicalNonErhua(chars, i + 1)) {
      char tone = (!py.empty() && py.back() >= '1' && py.back() <= '5') ? py.back() : '5';
      std::string base = (!py.empty() && py.back() >= '1' && py.back() <= '5')
                             ? py.substr(0, py.size() - 1)
                             : py;
      MergedSyl s;
      s.c_start = i;
      s.c_end = i + 2;
      s.cps = {chars[i], chars[i + 1]};
      s.py = base + "r" + tone;
      ms.push_back(std::move(s));
      i += 2;
    } else {
      MergedSyl s;
      s.c_start = i;
      s.c_end = i + 1;
      s.cps = {chars[i]};
      s.py = py;
      ms.push_back(std::move(s));
      i += 1;
    }
  }

  const size_t n_syls = ms.size();

  // 4. Reduplication A-一-A / A-不-A neutral tone
  for (size_t k = 1; k + 1 < n_syls; ++k) {
    if (ms[k].cps.size() == 1 && (ms[k].cps[0] == U'一' || ms[k].cps[0] == U'不') &&
        ms[k - 1].cps == ms[k + 1].cps && !ms[k].py.empty()) {
      ms[k].py.back() = '5';
    }
  }

  // 5. '一' / '不' tone sandhi (exact parity with scripts/text_frontend.py)
  for (size_t k = 0; k < n_syls; ++k) {
    if (ms[k].cps.size() != 1 || ms[k].py.empty()) continue;
    char32_t ch = ms[k].cps[0];
    if (ch == U'不' && ms[k].py.rfind("bu", 0) == 0 && k + 1 < n_syls) {
      char nxt_t = ms[k + 1].py.empty() ? '\0' : ms[k + 1].py.back();
      if (nxt_t == '4' && ms[k].py.back() != '5') {
        ms[k].py = "bu2";
      }
    } else if (ch == U'一' && ms[k].py.rfind("yi", 0) == 0 && ms[k].py.back() != '5') {
      char32_t prev_c = (k > 0 && !ms[k - 1].cps.empty()) ? ms[k - 1].cps.back() : 0;
      char32_t next_c = (k + 1 < n_syls && !ms[k + 1].cps.empty()) ? ms[k + 1].cps.front() : 0;
      bool keep_yi1 =
          (k + 1 >= n_syls) ||
          (kYiKeepPrev.count(prev_c) > 0) ||
          (kYiKeepNext.count(next_c) > 0) ||
          (kDigitsZh.count(next_c) > 0 && kYiDigitExempt.count(next_c) == 0);
      if (keep_yi1) {
        ms[k].py = "yi1";
      } else {
        char nxt_t = ms[k + 1].py.empty() ? '\0' : ms[k + 1].py.back();
        if (nxt_t == '4') {
          ms[k].py = "yi2";
        } else if (nxt_t == '1' || nxt_t == '2' || nxt_t == '3') {
          ms[k].py = "yi4";
        }
      }
    }
  }

  // 6. Map character indices -> syllable indices and build word spans
  std::vector<size_t> syl_of_char(n, 0);
  for (size_t si = 0; si < n_syls; ++si) {
    for (size_t ci = ms[si].c_start; ci < ms[si].c_end; ++ci) {
      syl_of_char[ci] = si;
    }
  }

  std::vector<std::pair<size_t, size_t>> word_spans;
  std::unordered_set<size_t> word_start_syls;
  for (const auto& seg : segs) {
    size_t c0 = seg.first;
    size_t c1 = seg.second;
    if (c0 < n) {
      size_t s0 = syl_of_char[c0];
      size_t s1 = syl_of_char[std::min(c1 - 1, n - 1)] + 1;
      if (word_spans.empty() || s0 >= word_spans.back().second) {
        word_spans.emplace_back(s0, s1);
      } else {
        word_spans.back().second = std::max(word_spans.back().second, s1);
      }
      bool is_enclitic = (c1 - c0 == 1 && kEncliticParticles.count(chars[c0]) > 0);
      if (!is_enclitic && (c0 == 0 || syl_of_char[c0] != syl_of_char[c0 - 1])) {
        word_start_syls.insert(s0);
      }
    }
  }

  // 7. Third-tone sandhi (word-scoped pass + cross-word pass)
  auto sandhi_run = [&](size_t lo, size_t hi) {
    size_t run_len = hi - lo;
    if (run_len == 2) {
      ms[lo].py.back() = '2';
    } else if (run_len == 3) {
      ms[lo].py.back() = '2';
      ms[lo + 1].py.back() = '2';
    } else if (run_len >= 4) {
      size_t pos = lo;
      while (hi - pos > 3) {
        ms[pos].py.back() = '2';
        pos += 2;
      }
      if (hi - pos == 3) {
        ms[pos].py.back() = '2';
        ms[pos + 1].py.back() = '2';
      } else if (hi - pos == 2) {
        ms[pos].py.back() = '2';
      }
    }
  };

  auto ends_with_3 = [&](size_t idx) -> bool {
    return !ms[idx].py.empty() && ms[idx].py.back() == '3';
  };

  std::vector<bool> locked(n_syls, false);
  for (const auto& ws : word_spans) {
    if (ws.second - ws.first >= 2) {
      size_t k = ws.first;
      while (k < ws.second) {
        if (!ends_with_3(k)) {
          ++k;
          continue;
        }
        size_t r_end = k + 1;
        while (r_end < ws.second && ends_with_3(r_end)) ++r_end;
        if (r_end - k >= 2) {
          sandhi_run(k, r_end);
          for (size_t li = k; li < r_end; ++li) locked[li] = true;
        }
        k = r_end;
      }
    }
  }

  for (size_t k = 0; k < n_syls;) {
    if (locked[k] || !ends_with_3(k)) {
      ++k;
      continue;
    }
    size_t r_end = k + 1;
    while (r_end < n_syls && !locked[r_end] && ends_with_3(r_end)) ++r_end;
    if (r_end - k >= 2) {
      sandhi_run(k, r_end);
    } else if (r_end < n_syls && ends_with_3(r_end)) {
      ms[k].py.back() = '2';
    }
    k = r_end;
  }

  // 8. Prosodic phrase boundaries (b0 = 3 for long spans >= 9 syls)
  std::unordered_set<size_t> phrase_start_syls;
  if (n_syls >= 9) {
    std::vector<size_t> sorted_ws(word_start_syls.begin(), word_start_syls.end());
    std::sort(sorted_ws.begin(), sorted_ws.end());
    size_t last_phr = 0;
    for (size_t ws : sorted_ws) {
      if (ws > 0 && (ws - last_phr) >= 5 && (n_syls - ws) >= 3) {
        phrase_start_syls.insert(ws);
        last_phr = ws;
      }
    }
  }

  // 9. Split each syllable into phoneme tokens + boundary IDs
  units.reserve(n_syls);
  std::vector<std::string> ph_strs;
  for (size_t idx = 0; idx < n_syls; ++idx) {
    SplitZhSyllable(ms[idx].py, ph_strs);
    SyllableUnit u;
    u.char_start = ms[idx].c_start;
    u.char_end = ms[idx].c_end;
    if (!ph_strs.empty()) {
      int64_t b0 = 1;
      if (idx == 0) b0 = first_bound;
      else if (phrase_start_syls.count(idx) > 0) b0 = 3;
      else if (word_start_syls.count(idx) > 0) b0 = 2;
      for (size_t pi = 0; pi < ph_strs.size(); ++pi) {
        PhonemeToken t;
        t.phoneme_id = TokenId(ph_strs[pi]);
        t.lang_id = 1;
        t.boundary_id = (pi == 0) ? b0 : 0;
        u.tokens.push_back(t);
      }
    }
    units.push_back(std::move(u));
  }
  return units;
}

std::vector<PhonemeToken> LexiconFrontend::EnWordToTokens(
    const std::string& word,
    int64_t first_bound) const {
  std::string low;
  low.reserve(word.size());
  for (char c : word) {
    low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }

  std::vector<std::string> phs;
  auto lookup = [&](const std::string& key) -> bool {
    auto it = en_words_.find(key);
    if (it == en_words_.end()) return false;
    for (const auto& p : it->second) {
      std::string tok = "en_" + p;
      if (tok2id_.count(tok) > 0) phs.push_back(std::move(tok));
    }
    return !phs.empty();
  };

  if (!lookup(low)) {
    // Try splitting hyphenated words (e.g. "wi-fi", "real-time")
    if (low.find('-') != std::string::npos) {
      std::string part;
      std::istringstream iss(low);
      while (std::getline(iss, part, '-')) {
        if (!part.empty()) lookup(part);
      }
    }
  }
  // Try stripping trailing 's / 'd / s if still empty
  if (phs.empty() && low.size() > 2 && low.substr(low.size() - 2) == "'s") {
    if (lookup(low.substr(0, low.size() - 2))) {
      phs.push_back("en_Z");
    }
  }
  if (phs.empty()) {
    // Letter fallback matching scripts/text_frontend.py
    for (char c : low) {
      std::string ap;
      switch (c) {
        case 'a': ap = "AE1"; break;
        case 'e': ap = "EH1"; break;
        case 'i': ap = "IH1"; break;
        case 'o': ap = "AA1"; break;
        case 'u': ap = "AH1"; break;
        default:
          if (c >= 'a' && c <= 'z') {
            ap.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
          }
          break;
      }
      if (!ap.empty()) {
        std::string tok = "en_" + ap;
        if (tok2id_.count(tok) > 0) phs.push_back(std::move(tok));
      }
    }
  }

  std::vector<PhonemeToken> out;
  out.reserve(phs.size());
  for (size_t i = 0; i < phs.size(); ++i) {
    out.push_back({TokenId(phs[i]), 2, (i == 0) ? first_bound : 0});
  }
  return out;
}

std::string LexiconFrontend::NormalizeZhNumber(const std::string& num_str,
                                               bool is_percent) const {
  std::string body = NumToZhRecursive(num_str);
  return is_percent ? ("百分之" + body) : body;
}

std::string LexiconFrontend::NormalizeEnNumber(const std::string& num_str,
                                               bool is_percent) const {
  std::string out;
  auto dot = num_str.find('.');
  if (dot != std::string::npos) {
    std::string int_p = num_str.substr(0, dot);
    std::string dec_p = num_str.substr(dot + 1);
    uint64_t iv = int_p.empty() ? 0 : std::stoull(int_p.substr(0, 12));
    out = IntToEn(iv) + " point";
    for (char c : dec_p) {
      if (c >= '0' && c <= '9') {
        out.push_back(' ');
        out += kEnOnes[c - '0'];
      }
    }
  } else if (!num_str.empty()) {
    uint64_t iv = std::stoull(num_str.substr(0, 12));
    out = IntToEn(iv);
  }
  if (is_percent) out += " percent";
  return out;
}

std::vector<PhonemeToken> LexiconFrontend::TextToTokens(
    const std::string& utf8_text) const {
  // Use SpeculativeStreamingFrontend in one-shot mode (committed_count=0 during
  // full text push) so offline and streaming share the EXACT same normalization
  // and phoneme rules.
  SpeculativeStreamingFrontend sfe(*this, default_lang_);
  std::vector<PhonemeToken> all;
  auto apply = [&](const std::vector<PhonemeUpdate>& ups) {
    for (const auto& u : ups) {
      if (!u.is_patch) {
        all.insert(all.end(), u.tokens.begin(), u.tokens.end());
      } else {
        size_t idx = static_cast<size_t>(std::max<int64_t>(0, u.from_global_idx));
        if (idx < all.size()) all.resize(idx);
        all.insert(all.end(), u.tokens.begin(), u.tokens.end());
      }
    }
  };
  apply(sfe.PushText(utf8_text, 0));
  apply(sfe.Finish(0));
  return all;
}

// ============================================================================
// SpeculativeStreamingFrontend (Zero-Delay CJK + Lookahead Patching)
// ============================================================================

SpeculativeStreamingFrontend::SpeculativeStreamingFrontend(
    const LexiconFrontend& frontend,
    const std::string& default_lang)
    : fe_(frontend),
      default_lang_(default_lang.empty() ? frontend.default_lang() : default_lang) {
  Reset();
}

void SpeculativeStreamingFrontend::Reset() {
  utf8_carry_.clear();
  bos_emitted_ = false;
  finished_ = false;
  pending_bound_ = 4;
  total_emitted_ = 0;
  seen_zh_ = false;
  seen_en_ = false;
  pending_hash_ = false;
  active_mode_ = ActiveMode::kNone;
  zh_first_bound_ = 4;
  zh_chars_.clear();
  zh_units_.clear();
  en_first_bound_ = 4;
  en_word_.clear();
  en_ph_start_ = 0;
  en_emitted_.clear();
  num_first_bound_ = 4;
  num_is_zh_ = true;
  num_str_.clear();
  num_has_percent_ = false;
  num_ph_start_ = 0;
  num_emitted_.clear();
  speculative_emits_ = 0;
  patches_emitted_ = 0;
  patches_clipped_ = 0;
}

void SpeculativeStreamingFrontend::EnsureBos(
    std::vector<PhonemeUpdate>& updates) {
  if (!bos_emitted_) {
    bos_emitted_ = true;
    EmitRawAppend({{fe_.bos_id(), 0, 0}}, updates);
  }
}

void SpeculativeStreamingFrontend::EmitRawAppend(
    const std::vector<PhonemeToken>& toks,
    std::vector<PhonemeUpdate>& updates) {
  if (toks.empty()) return;
  if (!updates.empty() && !updates.back().is_patch) {
    updates.back().tokens.insert(updates.back().tokens.end(), toks.begin(),
                                 toks.end());
  } else {
    PhonemeUpdate up;
    up.is_patch = false;
    up.from_global_idx = total_emitted_;
    up.tokens = toks;
    updates.push_back(std::move(up));
  }
  total_emitted_ += static_cast<int64_t>(toks.size());
}

void SpeculativeStreamingFrontend::EmitTailReconcile(
    int64_t base_global_idx,
    const std::vector<PhonemeToken>& old_tail,
    const std::vector<PhonemeToken>& new_tail,
    std::vector<PhonemeUpdate>& updates) {
  // Find longest common prefix between old_tail and new_tail
  size_t lcp = 0;
  const size_t min_len = std::min(old_tail.size(), new_tail.size());
  while (lcp < min_len && old_tail[lcp] == new_tail[lcp]) ++lcp;

  if (lcp == old_tail.size()) {
    // Pure append: nothing already sent changed!
    if (lcp < new_tail.size()) {
      std::vector<PhonemeToken> suffix(new_tail.begin() + lcp, new_tail.end());
      EmitRawAppend(suffix, updates);
      speculative_emits_ += 1;
    }
    return;
  }

  // Some uncommitted phonemes changed (or length shrank/grew): emit Patch!
  int64_t diff_global = base_global_idx + static_cast<int64_t>(lcp);
  PhonemeUpdate up;
  up.is_patch = true;
  up.from_global_idx = diff_global;
  up.tokens.assign(new_tail.begin() + lcp, new_tail.end());
  updates.push_back(std::move(up));
  total_emitted_ = diff_global + static_cast<int64_t>(new_tail.size() - lcp);
  patches_emitted_ += 1;
}

void SpeculativeStreamingFrontend::ReconcileZh(
    int64_t committed_count,
    std::vector<PhonemeUpdate>& updates) {
  if (zh_chars_.empty()) return;

  // Atomic Syllable Commit Barrier:
  // Any previously emitted unit with ph_start < committed_count is FROZEN
  // (already committed or straddling commit boundary -> must NEVER be altered).
  size_t freeze_units = 0;
  while (freeze_units < zh_units_.size() &&
         zh_units_[freeze_units].ph_start < committed_count) {
    ++freeze_units;
  }

  const size_t freeze_char_idx =
      (freeze_units > 0) ? zh_units_[freeze_units - 1].char_end : 0;
  const int64_t freeze_ph_start =
      (freeze_units > 0) ? zh_units_[freeze_units - 1].ph_end
                         : (zh_units_.empty() ? total_emitted_
                                              : zh_units_[0].ph_start);

  // Run full span analysis on zh_chars_ (super fast: <30 us for typical clauses)
  auto full_units = fe_.ZhSpanToUnits(zh_chars_, zh_first_bound_);

  // Detect whether full_units wanted to alter anything inside the frozen prefix
  bool clipped = false;
  if (freeze_units > 0) {
    size_t check_n = std::min(freeze_units, full_units.size());
    for (size_t i = 0; i < check_n; ++i) {
      if (full_units[i].char_start != zh_units_[i].char_start ||
          full_units[i].char_end != zh_units_[i].char_end ||
          full_units[i].tokens != zh_units_[i].tokens) {
        clipped = true;
        break;
      }
    }
    if (clipped) patches_clipped_ += 1;
  }

  // Collect old mutable tail tokens (from freeze_units onwards)
  std::vector<PhonemeToken> old_tail;
  for (size_t i = freeze_units; i < zh_units_.size(); ++i) {
    old_tail.insert(old_tail.end(), zh_units_[i].tokens.begin(),
                    zh_units_[i].tokens.end());
  }

  // Build new mutable units starting at freeze_char_idx
  std::vector<EmittedUnit> new_units;
  new_units.reserve(full_units.size());
  for (size_t i = 0; i < freeze_units; ++i) {
    new_units.push_back(zh_units_[i]);
  }

  std::vector<PhonemeToken> new_tail;
  int64_t cursor = freeze_ph_start;
  bool aligned = false;
  for (const auto& u : full_units) {
    if (u.char_start < freeze_char_idx) {
      // Edge case: a syllable merged across freeze_char_idx (e.g., frozen char + '儿').
      // Re-emit only the unfrozen suffix char(s) independently so alignment never breaks.
      if (u.char_end > freeze_char_idx) {
        std::vector<char32_t> tail_cps(zh_chars_.begin() + freeze_char_idx,
                                       zh_chars_.begin() + u.char_end);
        auto sub = fe_.ZhSpanToUnits(tail_cps, 1);
        for (const auto& su : sub) {
          EmittedUnit eu;
          eu.char_start = freeze_char_idx + su.char_start;
          eu.char_end = freeze_char_idx + su.char_end;
          eu.ph_start = cursor;
          eu.ph_end = cursor + static_cast<int64_t>(su.tokens.size());
          eu.tokens = su.tokens;
          new_tail.insert(new_tail.end(), eu.tokens.begin(), eu.tokens.end());
          cursor = eu.ph_end;
          new_units.push_back(std::move(eu));
        }
        aligned = true;
      }
      continue;
    }
    aligned = true;
    EmittedUnit eu;
    eu.char_start = u.char_start;
    eu.char_end = u.char_end;
    eu.ph_start = cursor;
    eu.ph_end = cursor + static_cast<int64_t>(u.tokens.size());
    eu.tokens = u.tokens;
    new_tail.insert(new_tail.end(), eu.tokens.begin(), eu.tokens.end());
    cursor = eu.ph_end;
    new_units.push_back(std::move(eu));
  }
  (void)aligned;

  EmitTailReconcile(freeze_ph_start, old_tail, new_tail, updates);
  zh_units_ = std::move(new_units);
}

void SpeculativeStreamingFrontend::ReconcileEn(
    int64_t committed_count,
    std::vector<PhonemeUpdate>& updates) {
  if (en_word_.empty()) return;
  auto new_toks = fe_.EnWordToTokens(en_word_, en_first_bound_);
  if (en_emitted_.empty()) {
    en_ph_start_ = total_emitted_;
    EmitRawAppend(new_toks, updates);
    en_emitted_ = std::move(new_toks);
    speculative_emits_ += 1;
    return;
  }
  if (en_ph_start_ < committed_count) {
    // Word already began committing; don't corrupt mid-word phonemes
    if (new_toks != en_emitted_) patches_clipped_ += 1;
    return;
  }
  EmitTailReconcile(en_ph_start_, en_emitted_, new_toks, updates);
  en_emitted_ = std::move(new_toks);
}

void SpeculativeStreamingFrontend::ReconcileNumber(
    int64_t committed_count,
    std::vector<PhonemeUpdate>& updates) {
  if (num_str_.empty()) return;
  std::vector<PhonemeToken> new_toks;
  if (num_is_zh_) {
    std::string zh_num = fe_.NormalizeZhNumber(num_str_, num_has_percent_);
    auto cps = LexiconFrontend::DecodeUtf8(zh_num);
    auto units = fe_.ZhSpanToUnits(cps, num_first_bound_);
    for (const auto& u : units) {
      new_toks.insert(new_toks.end(), u.tokens.begin(), u.tokens.end());
    }
  } else {
    std::string en_num = fe_.NormalizeEnNumber(num_str_, num_has_percent_);
    std::istringstream iss(en_num);
    std::string w;
    int64_t b = num_first_bound_;
    while (iss >> w) {
      auto wt = fe_.EnWordToTokens(w, b);
      new_toks.insert(new_toks.end(), wt.begin(), wt.end());
      b = 2;
    }
  }

  if (num_emitted_.empty()) {
    num_ph_start_ = total_emitted_;
    EmitRawAppend(new_toks, updates);
    num_emitted_ = std::move(new_toks);
    speculative_emits_ += 1;
    return;
  }
  if (num_ph_start_ < committed_count) {
    if (new_toks != num_emitted_) patches_clipped_ += 1;
    return;
  }
  EmitTailReconcile(num_ph_start_, num_emitted_, new_toks, updates);
  num_emitted_ = std::move(new_toks);
}

void SpeculativeStreamingFrontend::FinalizeActive(
    int64_t committed_count,
    std::vector<PhonemeUpdate>& updates) {
  if (active_mode_ == ActiveMode::kZh) {
    zh_chars_.clear();
    zh_units_.clear();
    pending_bound_ = 2;
  } else if (active_mode_ == ActiveMode::kEn) {
    if (!en_word_.empty() && en_emitted_.empty()) {
      ReconcileEn(committed_count, updates);
    }
    en_word_.clear();
    en_emitted_.clear();
    pending_bound_ = 2;
  } else if (active_mode_ == ActiveMode::kNumber) {
    num_str_.clear();
    num_has_percent_ = false;
    num_emitted_.clear();
    pending_bound_ = 2;
  }
  active_mode_ = ActiveMode::kNone;
}

std::vector<PhonemeUpdate> SpeculativeStreamingFrontend::PushText(
    const std::string& utf8_chunk,
    int64_t committed_count) {
  std::vector<PhonemeUpdate> updates;
  if (finished_ || utf8_chunk.empty()) return updates;

  auto cps = DecodeUtf8Streaming(utf8_chunk, utf8_carry_);
  if (cps.empty()) return updates;
  EnsureBos(updates);

  // Quick lookahead inside the current chunk to detect whether Chinese is present
  // (helps initial number language selection when a chunk starts with digits + CJK).
  if (!seen_zh_ && !seen_en_) {
    for (char32_t raw_cp : cps) {
      if (LexiconFrontend::IsCjk(raw_cp)) {
        seen_zh_ = true;
        break;
      }
    }
  }

  for (size_t i = 0; i < cps.size(); ++i) {
    char32_t cp = LexiconFrontend::NormalizeChar(cps[i]);

    // Handle Bznsyp prosody markers '#1'..'#4'
    if (pending_hash_) {
      pending_hash_ = false;
      if (cp >= U'1' && cp <= U'4') {
        FinalizeActive(committed_count, updates);
        if (cp != U'4') {
          int64_t b = 2 + static_cast<int64_t>(cp - U'1');
          pending_bound_ = std::max(pending_bound_, b);
        }
        continue;
      }
    }
    if (cp == U'#') {
      pending_hash_ = true;
      continue;
    }

    // 1. Chinese CJK character: ZERO holdback! Append & reconcile immediately.
    if (LexiconFrontend::IsCjk(cp)) {
      seen_zh_ = true;
      if (active_mode_ == ActiveMode::kNumber && num_is_zh_ && !num_str_.empty()) {
        // Merge Chinese number into the same Chinese span? No, already emitted as ZH;
        // finalize number and start new Chinese span with boundary 2 (or 1).
        FinalizeActive(committed_count, updates);
      } else if (active_mode_ != ActiveMode::kNone && active_mode_ != ActiveMode::kZh) {
        FinalizeActive(committed_count, updates);
      }
      if (active_mode_ != ActiveMode::kZh) {
        active_mode_ = ActiveMode::kZh;
        zh_first_bound_ = pending_bound_;
        zh_chars_.clear();
        zh_units_.clear();
      }
      zh_chars_.push_back(cp);
      // Coalesce consecutive CJK chars within the same PushText call before reconciling,
      // while still emitting immediately if chunk has 1 char or ends here!
      bool next_is_cjk = (i + 1 < cps.size()) &&
                         LexiconFrontend::IsCjk(LexiconFrontend::NormalizeChar(cps[i + 1]));
      if (!next_is_cjk) {
        ReconcileZh(committed_count, updates);
      }
      continue;
    }

    // 2. Digit / decimal point / '%'
    if (IsAsciiDigit(cp)) {
      if (active_mode_ != ActiveMode::kNumber) {
        FinalizeActive(committed_count, updates);
        active_mode_ = ActiveMode::kNumber;
        num_first_bound_ = pending_bound_;
        if (default_lang_ == "en" && !seen_zh_) {
          num_is_zh_ = false;
        } else {
          num_is_zh_ = seen_zh_ || !seen_en_;
        }
        num_str_.clear();
        num_has_percent_ = false;
        num_emitted_.clear();
      }
      num_str_.push_back(static_cast<char>(cp));
      bool next_is_num_cont = false;
      if (i + 1 < cps.size()) {
        char32_t nxt = LexiconFrontend::NormalizeChar(cps[i + 1]);
        if (IsAsciiDigit(nxt) || nxt == U'%' ||
            (nxt == U'.' && num_str_.find('.') == std::string::npos)) {
          next_is_num_cont = true;
        }
      }
      if (!next_is_num_cont) {
        ReconcileNumber(committed_count, updates);
      }
      continue;
    }

    if (active_mode_ == ActiveMode::kNumber) {
      if (cp == U'%' && !num_has_percent_) {
        num_has_percent_ = true;
        ReconcileNumber(committed_count, updates);
        FinalizeActive(committed_count, updates);
        continue;
      }
      if (cp == U'.' && num_str_.find('.') == std::string::npos) {
        // Could be decimal point (e.g. 3.14) or sentence period (e.g. "2026.")
        bool next_is_digit =
            (i + 1 < cps.size()) &&
            IsAsciiDigit(LexiconFrontend::NormalizeChar(cps[i + 1]));
        if (next_is_digit) {
          num_str_.push_back('.');
          continue;
        }
      }
      // Number ended
      FinalizeActive(committed_count, updates);
    }

    // 3. English letters (and internal ' or -)
    if (IsAsciiAlpha(cp) ||
        (active_mode_ == ActiveMode::kEn && (cp == U'\'' || cp == U'-'))) {
      seen_en_ = true;
      if (active_mode_ != ActiveMode::kEn) {
        FinalizeActive(committed_count, updates);
        active_mode_ = ActiveMode::kEn;
        en_first_bound_ = pending_bound_;
        en_word_.clear();
        en_emitted_.clear();
      }
      en_word_.push_back(static_cast<char>(cp));
      if (i + 1 < cps.size()) {
        char32_t nxt = LexiconFrontend::NormalizeChar(cps[i + 1]);
        if (!(IsAsciiAlpha(nxt) || nxt == U'\'' || nxt == U'-')) {
          ReconcileEn(committed_count, updates);
        }
      }
      continue;
    }

    // 4. Punctuation
    if (IsPuncChar(cp)) {
      FinalizeActive(committed_count, updates);
      std::string p(1, static_cast<char>(cp));
      int64_t pid = fe_.TokenId(p);
      if (pid != fe_.unk_id()) {
        EmitRawAppend({{pid, 0, 0}}, updates);
      }
      pending_bound_ = 4;
      continue;
    }

    // 5. Whitespace / other separator finalizes active English/number token
    if (active_mode_ == ActiveMode::kEn || active_mode_ == ActiveMode::kNumber) {
      FinalizeActive(committed_count, updates);
    }
  }

  return updates;
}

std::vector<PhonemeUpdate> SpeculativeStreamingFrontend::Finish(
    int64_t committed_count) {
  std::vector<PhonemeUpdate> updates;
  if (finished_) return updates;
  EnsureBos(updates);
  if (active_mode_ == ActiveMode::kZh && !zh_chars_.empty()) {
    ReconcileZh(committed_count, updates);
  } else if (active_mode_ == ActiveMode::kEn && !en_word_.empty()) {
    ReconcileEn(committed_count, updates);
  } else if (active_mode_ == ActiveMode::kNumber && !num_str_.empty()) {
    ReconcileNumber(committed_count, updates);
  }
  FinalizeActive(committed_count, updates);
  EmitRawAppend({{fe_.eos_id(), 0, 0}}, updates);
  finished_ = true;
  return updates;
}

}  // namespace aethertts
