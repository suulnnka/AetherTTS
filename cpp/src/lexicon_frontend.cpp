#include "aethertts/lexicon_frontend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

// 本文件与 scripts/lexicon_frontend.py 逐函数对应（TN 数据表、数字读法、英文词处理、
// 推测式流式状态机）；修改任一侧时必须同步另一侧，并用 aethertts_tests /
// scripts/test_frontend.py 的 Python <-> C++ 一致性用例回归。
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
const char* kZhSectionUnits[4] = {"", "万", "亿", "万亿"};

// ---------------------------------------------------------------------------
// 英文数字词表（与 scripts/text_frontend.py 训练期规则同源）
// ---------------------------------------------------------------------------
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
const char* kEnScales[] = {
    "", " thousand", " million", " billion", " trillion", " quadrillion", " quintillion",
};
const std::unordered_map<int, std::string> kEnOrdSmall = {
    {1, "first"}, {2, "second"}, {3, "third"}, {5, "fifth"}, {8, "eighth"}, {9, "ninth"}, {12, "twelfth"},
};
const char* kEnMonths[12] = {
    "january", "february", "march",     "april",   "may",      "june",
    "july",    "august",   "september", "october", "november", "december",
};
// 标准字母名（与 CMUdict 单字母词条一致；"a" 取字母名而非冠词）
const std::unordered_map<std::string, std::string> kEnLetterNames = {
    {"a", "EY1"},     {"b", "B IY1"},  {"c", "S IY1"},  {"d", "D IY1"},
    {"e", "IY1"},     {"f", "EH1 F"},  {"g", "JH IY1"}, {"h", "EY1 CH"},
    {"i", "AY1"},     {"j", "JH EY1"}, {"k", "K EY1"},  {"l", "EH1 L"},
    {"m", "EH1 M"},   {"n", "EH1 N"},  {"o", "OW1"},    {"p", "P IY1"},
    {"q", "K Y UW1"}, {"r", "AA1 R"},  {"s", "EH1 S"},  {"t", "T IY1"},
    {"u", "Y UW1"},   {"v", "V IY1"},  {"w", "D AH1 B AH0 L Y UW0"},
    {"x", "EH1 K S"}, {"y", "W AY1"},  {"z", "Z IY1"},
};
// 带句点缩写 -> 展开（键不含末尾句点；"e.g" / "i.e" / "a.m" / "p.m" 为多点形式）
const std::unordered_map<std::string, std::string> kEnAbbrev = {
    {"mr", "mister"},     {"mrs", "missus"},     {"ms", "ms"},         {"dr", "doctor"},
    {"prof", "professor"}, {"vs", "versus"},     {"etc", "et cetera"}, {"inc", "incorporated"},
    {"ltd", "limited"},   {"co", "company"},     {"no", "number"},     {"st", "street"},
    {"mt", "mount"},      {"jr", "junior"},      {"sr", "senior"},     {"ave", "avenue"},
    {"blvd", "boulevard"}, {"rd", "road"},       {"ct", "court"},      {"dept", "department"},
    {"approx", "approximately"},                 {"gov", "government"}, {"hr", "hours"},
    {"jan", "january"},   {"feb", "february"},   {"mar", "march"},     {"apr", "april"},
    {"jun", "june"},      {"jul", "july"},       {"aug", "august"},
    {"sep", "september"}, {"sept", "september"}, {"oct", "october"},   {"nov", "november"},
    {"dec", "december"},
    {"e.g", "for example"}, {"i.e", "that is"},  {"a.m", "am"},        {"p.m", "pm"},
    {"u.s", "us"},        {"u.s.a", "usa"},      {"u.k", "uk"},        {"u.n", "un"},
    {"e.u", "eu"},        {"d.c", "dc"},         {"n.y", "ny"},
    {"ph.d", "phd"},      {"m.d", "md"},         {"b.a", "ba"},        {"m.a", "ma"},
    {"m.b.a", "mba"},
};
const std::unordered_set<std::string> kEnAbbrevDotted = {"e.g", "i.e", "a.m", "p.m"};
const std::unordered_set<std::string> kEnAbbrevNeedsNumber = {"no"};  // "no." 仅在后面紧跟数字时读 number
const std::unordered_set<std::string> kEnInitialismParts = {"ph", "md", "dj", "mc", "vp"};  // Ph.D. / M.D.
const std::unordered_set<std::string> kEnAbbrevSingle = {  // 展开结果全是单字母的按字母名读
    "us", "usa", "uk", "un", "eu", "dc", "ny", "phd", "md", "ba", "ma", "mba", "am", "pm",
};
// 全大写且 ≤3 字母时仍应按字母读的常见缩略词（排除 IS/TO/GO/IN/ON/OR/AN 等普通虚词）
const std::unordered_set<std::string> kEnCapsCommonWords = {
    "us", "it", "am", "pm", "un", "id", "io", "qa", "pr", "ap", "ac", "bc", "ad", "bp", "ep", "lp",
    "er", "ms", "ba", "ma", "pa", "dj", "mc", "vp", "os", "ui", "ux", "ip", "tv", "pc", "cd", "ok",
    "uk", "eu", "dc", "ny", "hr", "ai",
};
// 英文长句流式韵律短语界 (boundary_id=3) 触发虚词
const std::unordered_set<std::string> kEnPhraseBreakWords = {
    "and", "but", "or", "because", "although", "though", "while", "when", "where",
    "which", "who", "whose", "with", "from", "into", "about", "after", "before",
    "until", "since", "through", "without", "during", "between", "against", "under",
    "however", "therefore", "whether",
};
// 缩写粘着词（'s / 're ...），仅在整词未命中词典时使用
const std::unordered_map<std::string, std::string> kEnClitics = {
    {"d", "D"}, {"ll", "AH0 L"}, {"re", "ER0"}, {"ve", "V"}, {"m", "M"},
};
const std::unordered_set<std::string> kEnSibilantPhs = {"en_S", "en_Z", "en_SH", "en_ZH", "en_CH", "en_JH"};
const std::unordered_set<std::string> kEnVoicelessPhs = {"en_P", "en_T", "en_K", "en_F", "en_TH"};
const std::string kEnNumSeparators = ".,:/-~";

// ---------------------------------------------------------------------------
// 中文数字 / 单位表
// ---------------------------------------------------------------------------
// 可紧跟在阿拉伯数字后面的中文量词 / 单位（流式前端做最长前缀匹配后并入同一音节串）
const std::vector<std::string> kZhNumUnits = {
    "年", "月", "日", "号", "天", "周", "星期", "礼拜", "小时", "分钟", "分", "秒", "点", "时", "季度",
    "年度", "年代", "世纪", "点钟", "点半", "点多", "月份", "月底",
    "岁", "个", "位", "名", "只", "条", "辆", "艘", "架", "颗", "棵", "张", "把", "块", "家", "种", "次",
    "回", "遍", "间", "座", "份", "双", "对", "群", "排", "层", "楼", "期", "页", "章", "篇", "封", "桶",
    "瓶", "杯", "盒", "袋", "本", "支", "枚", "倍", "成", "折", "度", "元", "角", "毛", "斤", "克",
    "千克", "公斤", "吨", "米", "千米", "公里", "厘米", "毫米", "升", "毫升", "人", "届", "场", "部",
    "台", "套", "件", "顿", "道", "句", "字", "声", "下", "起", "票", "股", "个月", "周年",
    "万", "亿", "百", "千", "万人", "亿元", "万元", "万股",
};

std::unordered_set<std::string> BuildSet(const std::vector<std::string>& items) {
  std::unordered_set<std::string> out;
  for (const auto& s : items) out.insert(s);
  return out;
}

std::unordered_set<std::string> BuildPrefixes(const std::vector<std::string>& items) {
  std::unordered_set<std::string> out;
  for (const auto& u : items) {
    const auto cps = LexiconFrontend::DecodeUtf8(u);
    std::string pref;
    for (char32_t cp : cps) {
      pref += LexiconFrontend::EncodeUtf8Char(cp);
      out.insert(pref);
    }
  }
  return out;
}

const std::unordered_set<std::string> kZhNumUnitSet = BuildSet(kZhNumUnits);
const std::unordered_set<std::string> kZhUnitPrefixes = BuildPrefixes(kZhNumUnits);
const std::unordered_set<std::string> kZhYearUnits = {"年", "年度", "年代"};
// 这些单位前面的 "2" 不读 "两"（二月 / 二日 / 二号 ...）
const std::unordered_set<std::string> kZhNoLiangUnits = {"月", "日", "号", "世纪", "年度", "年代"};
// ≥3 位数字遇到这些单位时逐位读（1203室 / 302路）
const std::unordered_set<std::string> kZhIdUnits = {"号", "室", "房", "座", "栋", "路", "线", "单元", "车厢"};
const std::unordered_map<std::string, std::string> kZhTemp = {
    {"c", "摄氏度"}, {"f", "华氏度"}, {"deg", "度"},
};
const std::unordered_map<std::string, std::string> kZhCur = {
    {"yuan", "元"}, {"dollar", "美元"}, {"euro", "欧元"}, {"pound", "英镑"},
};
const std::unordered_map<std::string, std::string> kEnCur = {
    {"yuan", "yuan"}, {"dollar", "dollar"}, {"euro", "euro"}, {"pound", "pound"},
};

std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  char back = dir.back();
  if (back == '/' || back == '\\') return dir + name;
  return dir + "/" + name;
}

bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() &&
         s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool EndsWith(const std::u32string& s, const std::u32string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string LowerAscii(const std::string& s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

bool IsAsciiAlphaStr(const std::string& s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return false;
  }
  return true;
}

// Python str.isupper(): 至少一个字母且没有小写字母
bool IsAllUpper(const std::string& s) {
  bool any = false;
  for (unsigned char c : s) {
    if (c >= 'a' && c <= 'z') return false;
    if (c >= 'A' && c <= 'Z') any = true;
  }
  return any;
}

std::vector<std::string> SplitWs(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream iss(s);
  std::string w;
  while (iss >> w) out.push_back(w);
  return out;
}

// Collapse a sorted range so that the last of every run of equal keys wins, matching the
// map[key] = value semantics on repeated TSV lines.
template <typename T, typename KeyOf>
void KeepLastPerKey(std::vector<T>& rows, KeyOf key_of) {
  size_t w = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (w > 0 && key_of(rows[w - 1]) == key_of(rows[i])) {
      rows[w - 1] = rows[i];
    } else {
      rows[w++] = rows[i];
    }
  }
  rows.resize(w);
  rows.shrink_to_fit();
}

// Binary search a sorted index whose rows are keyed by their (key_off, key_len) bytes of blob.
template <typename T>
const T* FindByKey(const std::vector<T>& rows, const std::string& blob, std::string_view key) {
  auto it = std::lower_bound(rows.begin(), rows.end(), key, [&](const T& e, std::string_view k) {
    return std::string_view(blob.data() + e.key_off, e.key_len) < k;
  });
  if (it == rows.end()) return nullptr;
  return std::string_view(blob.data() + it->key_off, it->key_len) == key ? &*it : nullptr;
}

std::string Utf32ToStr(const std::u32string& s) {
  std::vector<char32_t> cps(s.begin(), s.end());
  return LexiconFrontend::EncodeUtf8(cps);
}

std::u32string StrToUtf32(const std::string& s) {
  auto cps = LexiconFrontend::DecodeUtf8(s);
  return std::u32string(cps.begin(), cps.end());
}

bool IsAsciiDigitCp(char32_t cp) { return cp >= U'0' && cp <= U'9'; }

bool IsAsciiAlpha(char32_t cp) {
  return (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
}

bool IsNumSep(char32_t cp) {
  return cp == U'.' || cp == U',' || cp == U':' || cp == U'/' || cp == U'-' || cp == U'~';
}

bool IsDigitByte(char c) { return c >= '0' && c <= '9'; }

std::string StripLast(std::string s) {  // "twenty" -> "twent"
  if (!s.empty()) s.pop_back();
  return s;
}

std::string OrdSmall(int r) {
  auto it = kEnOrdSmall.find(r);
  return it != kEnOrdSmall.end() ? it->second : std::string(kEnOnes[r]) + "th";
}

std::string WithHead(uint64_t head_num, const std::string& last) {
  return (head_num > 0 ? EnCardinal(head_num) + " " : "") + last;
}

std::string JoinWords(const std::vector<std::string>& words) {
  std::string out;
  for (size_t i = 0; i < words.size(); ++i) {
    if (i) out += " ";
    out += words[i];
  }
  return out;
}

void AppendWords(std::vector<std::string>& dst, const std::vector<std::string>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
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

// ---------------------------------------------------------------------------
// 数字读法（内部工具）
// ---------------------------------------------------------------------------
std::string ZhSection(int s) {
  const int th = s / 1000, hu = (s / 100) % 10, te = (s / 10) % 10, on = s % 10;
  std::string out;
  if (th) out += std::string(kZhDigitsUtf8[th]) + "千";
  if (hu) {
    out += std::string(kZhDigitsUtf8[hu]) + "百";
  } else if (th && (te || on) && !EndsWith(out, "零")) {
    out += "零";
  }
  if (te) {
    out += std::string(kZhDigitsUtf8[te]) + "十";
  } else if ((th || hu) && on && !EndsWith(out, "零")) {
    out += "零";
  }
  if (on) out += kZhDigitsUtf8[on];
  return out;
}

std::string ZhDigits(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (IsDigitByte(c)) out += kZhDigitsUtf8[c - '0'];
  }
  return out;
}

std::string EnThree(int v) {
  if (v < 20) return kEnOnes[v];
  if (v < 100) {
    std::string t = kEnTens[v / 10];
    if (v % 10 != 0) t += std::string(" ") + kEnOnes[v % 10];
    return t;
  }
  std::string t = std::string(kEnOnes[v / 100]) + " hundred";
  if (v % 100 != 0) t += " " + EnThree(v % 100);
  return t;
}

std::vector<std::string> EnDigits(const std::string& s) {
  std::vector<std::string> out;
  for (char c : s) {
    if (IsDigitByte(c)) out.push_back(kEnOnes[c - '0']);
  }
  return out;
}

uint64_t Pow1000(int i) {
  uint64_t v = 1;
  for (int k = 0; k < i; ++k) v *= 1000;
  return v;
}

std::vector<std::string> EnTime(int h, int m, int sec, bool has_ampm) {
  std::vector<std::string> words = SplitWs(EnCardinal(static_cast<uint64_t>(h)));
  if (m == 0 && sec == 0) {
    if (!has_ampm) words.push_back("o'clock");
  } else {
    if (m) {
      if (m < 10) words.push_back("oh");
      AppendWords(words, SplitWs(EnCardinal(static_cast<uint64_t>(m))));
    }
    if (sec) {
      AppendWords(words, SplitWs(EnCardinal(static_cast<uint64_t>(sec))));
      words.push_back("seconds");
    }
  }
  return words;
}

// 紧跟字母的 3–4 位编码：1080p -> ten eighty，720p -> seven twenty，h264 -> two six four
std::vector<std::string> EnCodeDigits(const std::string& d) {
  std::vector<std::string> out;
  if (d.size() == 4 && (d[0] == '1' || d[0] == '2')) {
    AppendWords(out, SplitWs(EnCardinal(static_cast<uint64_t>(std::stoul(d.substr(0, 2))))));
    AppendWords(out, SplitWs(EnCardinal(static_cast<uint64_t>(std::stoul(d.substr(2))))));
    return out;
  }
  if (d.size() == 3) {
    AppendWords(out, SplitWs(EnCardinal(static_cast<uint64_t>(std::stoul(d.substr(0, 1))))));
    AppendWords(out, SplitWs(EnCardinal(static_cast<uint64_t>(std::stoul(d.substr(1))))));
    return out;
  }
  return EnDigits(d);
}

struct NumPiece {
  int kind = 0;  // 0: 数字段, 1: 连接词, 2: 标点
  std::string zh;
  std::vector<std::string> en;
  char32_t punct = 0;
};

// 数字主体 -> (数字段, 段间分隔符, 末尾悬挂分隔符)
void NumSplit(const std::u32string& body, std::vector<std::string>& groups,
              std::vector<char32_t>& seps, char32_t& trailing) {
  std::u32string cur;
  for (char32_t c : body) {
    if (IsNumSep(c)) {
      seps.push_back(c);
      groups.push_back(Utf32ToStr(cur));
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  groups.push_back(Utf32ToStr(cur));
  trailing = 0;
  if (!body.empty() && IsNumSep(body.back())) {
    trailing = seps.back();
    seps.pop_back();
    groups.pop_back();
  }
}

bool AllDigitGroups(const std::vector<std::string>& groups) {
  if (groups.empty()) return false;
  for (const auto& g : groups) {
    if (g.empty()) return false;
    for (char c : g) {
      if (!IsDigitByte(c)) return false;
    }
  }
  return true;
}

bool SameSep(const std::vector<char32_t>& seps) {
  for (char32_t s : seps) {
    if (s != seps.front()) return false;
  }
  return true;
}

int ToInt(const std::string& d) {
  return static_cast<int>(std::stoul(d.size() > 9 ? d.substr(0, 9) : d));
}

// 超出 64 位范围的超长数字串不会参与算术，只用于单复数等判断：返回非 1 即可
uint64_t SafeStoull(const std::string& d) {
  if (d.empty()) return 0;
  return d.size() <= 18 ? std::stoull(d) : 2;
}

}  // namespace

// ---------------------------------------------------------------------------
// 数字读法（公开，供测试与调试）
// ---------------------------------------------------------------------------
std::string ZhCardinal(uint64_t n, bool liang) {
  if (n == 0) return "零";
  if (n < 10) return (liang && n == 2) ? std::string("两") : std::string(kZhDigitsUtf8[n]);
  if (n < 20) return std::string("十") + (n == 10 ? "" : std::string(kZhDigitsUtf8[n % 10]));
  if (liang) {
    switch (n) {
      case 200: return "两百";
      case 2000: return "两千";
      case 20000: return "两万";
      case 200000000: return "两亿";
      default: break;
    }
  }
  std::vector<int> sections;
  uint64_t m = n;
  while (m > 0) {
    sections.push_back(static_cast<int>(m % 10000));
    m /= 10000;
  }
  std::vector<std::string> parts;
  for (int i = static_cast<int>(sections.size()) - 1; i >= 0; --i) {
    int s = sections[i];
    if (s == 0) {
      if (!parts.empty() && !EndsWith(parts.back(), "零")) parts.push_back("零");
      continue;
    }
    if (i < static_cast<int>(sections.size()) - 1 && s < 1000 && !parts.empty() &&
        !EndsWith(parts.back(), "零")) {
      parts.push_back("零");
    }
    std::string sec = ZhSection(s);
    if (i > 0 && s >= 10 && s < 20) sec = sec.substr(3);  // 十万 / 十五亿，不读 "一十万"
    parts.push_back(sec + kZhSectionUnits[std::min(i, 3)]);
  }
  std::string out;
  for (const auto& p : parts) out += p;
  while (EndsWith(out, "零")) out.resize(out.size() - 3);
  return out;
}

std::string EnCardinal(uint64_t n) {
  if (n == 0) return "zero";
  if (false) {  // 10^21 以上超出 uint64（Python 侧逐位读），此处不可达
    std::string s = std::to_string(n);
    std::vector<std::string> words;
    for (char c : s) words.push_back(kEnOnes[c - '0']);
    return JoinWords(words);
  }
  const int n_scales = static_cast<int>(sizeof(kEnScales) / sizeof(kEnScales[0]));
  std::vector<std::string> parts;
  for (int i = 0; i < n_scales; ++i) {
    uint64_t v = (n / Pow1000(i)) % 1000;
    if (v) parts.push_back(EnThree(static_cast<int>(v)) + kEnScales[i]);
  }
  std::vector<std::string> rev(parts.rbegin(), parts.rend());
  return JoinWords(rev);
}

std::string EnOrdinal(uint64_t n) {
  const int r = static_cast<int>(n % 100), o = static_cast<int>(n % 10);
  if (0 < r && r < 13) return WithHead(n - r, OrdSmall(r));
  if (13 <= r && r <= 19) return WithHead(n - r, std::string(kEnOnes[r]) + "th");
  if (r % 10 == 0) {
    if (r >= 20 && r <= 90) return WithHead(n - r, StripLast(kEnTens[r / 10]) + "ieth");
    std::vector<std::string> words = SplitWs(EnCardinal(n));
    if (!words.empty()) words.back() += "th";
    return JoinWords(words);
  }
  return WithHead(n - o, OrdSmall(o));
}

std::string EnYear(int n) {
  const int hi = n / 100, lo = n % 100;
  if (n % 1000 == 0) return EnCardinal(static_cast<uint64_t>(n));
  if (2001 <= n && n <= 2009) return "two thousand " + EnCardinal(static_cast<uint64_t>(lo));
  if (lo == 0) return EnCardinal(static_cast<uint64_t>(hi)) + " hundred";
  if (lo < 10) return EnCardinal(static_cast<uint64_t>(hi)) + " oh " + EnCardinal(static_cast<uint64_t>(lo));
  return EnCardinal(static_cast<uint64_t>(hi)) + " " + EnCardinal(static_cast<uint64_t>(lo));
}

std::string EnDecade(int n) {
  const int hi = n / 100, lo = n % 100;
  if (n == 2000) return "two thousands";
  if (hi == 0) return lo >= 20 ? StripLast(kEnTens[lo / 10]) + "ies" : EnCardinal(static_cast<uint64_t>(n)) + "s";
  if (lo == 0) return EnCardinal(static_cast<uint64_t>(hi)) + " hundreds";
  if (lo == 10) return EnCardinal(static_cast<uint64_t>(hi)) + " tens";
  return EnCardinal(static_cast<uint64_t>(hi)) + " " + StripLast(kEnTens[lo / 10]) + "ies";
}

// ---------------------------------------------------------------------------
// 数字表达式 -> 朗读片段（与 Python normalize_number 逐段对应）
// ---------------------------------------------------------------------------
std::vector<NumSegment> NormalizeNumber(const std::string& raw, bool is_zh, bool final,
                                        const std::string& next_letter,
                                        const std::string& zh_unit, bool no_liang) {
  std::vector<NumSegment> items;
  std::vector<std::string> seg;  // 待合并的中文片段 / 英文词

  auto flush = [&]() {
    if (seg.empty()) return;
    NumSegment ns;
    if (is_zh) {
      ns.kind = 0;
      for (const auto& x : seg) ns.text += x;
    } else {
      ns.kind = 1;
      ns.words = seg;
    }
    items.push_back(ns);
    seg.clear();
  };
  auto push_punct = [&](char32_t p) {
    flush();
    NumSegment ns;
    ns.kind = 2;
    ns.punct = static_cast<char>(p);
    items.push_back(ns);
  };
  auto add = [&](const std::string& w) {
    if (!w.empty()) seg.push_back(w);
  };
  auto add_words = [&](const std::vector<std::string>& ws) {
    for (const auto& w : ws) add(w);
  };

  // ---- 前缀：正负 / 货币 ----
  std::u32string s = StrToUtf32(raw);
  std::string sign, cur;
  size_t pos = 0;
  while (pos < s.size()) {
    const char32_t c = s[pos];
    if (c == U'￥' || c == U'¥') cur = "yuan";
    else if (c == U'$') cur = "dollar";
    else if (c == U'€') cur = "euro";
    else if (c == U'£') cur = "pound";
    else if (c == U'-') sign = "neg";
    else if (c == U'+') sign = "pos";
    else if (c == U'±') sign = "pm";
    else break;
    ++pos;
  }
  s = s.substr(pos);

  // ---- 后缀：百分比 / 温度 / 序数 / am-pm / 年代 ----
  const bool pct = !s.empty() && s.back() == U'%';
  if (pct) s.pop_back();
  std::string temp;
  const std::u32string kDegC = StrToUtf32("°c"), kDegF = StrToUtf32("°f");
  if (EndsWith(s, kDegC)) {
    temp = "c";
    s.resize(s.size() - 2);
  } else if (EndsWith(s, kDegF)) {
    temp = "f";
    s.resize(s.size() - 2);
  } else if (!s.empty() && s.back() == U'°') {
    temp = "deg";
    s.pop_back();
  }
  std::string ord_sfx, ampm;
  bool decade = false;
  if (s.size() >= 3 && IsAsciiDigitCp(s[s.size() - 3])) {
    const std::string two = Utf32ToStr(s.substr(s.size() - 2));
    if (two == "st" || two == "nd" || two == "rd" || two == "th") {
      ord_sfx = two;
      s.resize(s.size() - 2);
    }
  }
  if (!is_zh) {
    if (s.size() >= 3 && IsAsciiDigitCp(s[s.size() - 3])) {
      const std::string two = Utf32ToStr(s.substr(s.size() - 2));
      if (two == "am" || two == "pm") {
        ampm = two;
        s.resize(s.size() - 2);
      }
    }
    if (ampm.empty() && s.size() >= 2 && s.back() == U's' && IsAsciiDigitCp(s[s.size() - 2])) {
      decade = true;
      s.pop_back();
    }
  }

  // ---- 主体：数字段与分隔符 ----
  std::vector<std::string> groups;
  std::vector<char32_t> seps;
  char32_t trailing = 0;
  NumSplit(s, groups, seps, trailing);
  if (groups.size() > 1 && groups[0].empty()) groups[0] = "0";  // ".5" -> 0.5
  if (!AllDigitGroups(groups)) {
    flush();
    NumSegment ns;
    if (is_zh) {
      ns.kind = 0;
      ns.text = ZhDigits(Utf32ToStr(s));
    } else {
      ns.kind = 1;
      ns.words = EnDigits(Utf32ToStr(s));
    }
    items.push_back(ns);
    return items;
  }

  const bool liang = !zh_unit.empty() && !kZhNoLiangUnits.count(zh_unit) && !no_liang;
  std::string cents;  // 非空：货币的两位小数部分读作 cents
  std::vector<NumPiece> pieces;
  bool unit_consumed = false;  // 日期后的 "日 / 号" 已并入读法，不再重复追加

  auto zh_card = [&](const std::string& d) { return ZhCardinal(std::stoull(d), liang); };
  auto en_card = [&](const std::string& d) { return SplitWs(EnCardinal(std::stoull(d))); };
  auto plain = [&](const std::string& d) {
    NumPiece p;
    p.kind = 0;
    if (d.size() > 18) {  // 超出 64 位范围的超长数字：逐位读
      p.zh = ZhDigits(d);
      p.en = EnDigits(d);
    } else {
      p.zh = zh_card(d);
      p.en = en_card(d);
    }
    pieces.push_back(p);
  };
  auto conn = [&](const std::string& zh, std::vector<std::string> en) {
    NumPiece p;
    p.kind = 1;
    p.zh = zh;
    p.en = std::move(en);
    pieces.push_back(p);
  };

  // 无分隔符的单段数字（含年份 / 电话号码 / 编码 / 序数 / 年代规则）
  auto single = [&](const std::string& d) {
    const uint64_t n = SafeStoull(d);  // 超长：落入逐位读分支
    const bool code_like = d.size() >= 11 || (d.size() >= 8 && d.size() <= 10 && n % 1000000 != 0);
    NumPiece p;
    p.kind = 0;
    if (is_zh) {
      if (code_like || d.size() > 18 || (d.size() > 1 && d[0] == '0') ||
          (d.size() == 4 && kZhYearUnits.count(zh_unit) > 0) ||
          (d.size() == 4 && n >= 1900 && n <= 2099 && cur.empty() && zh_unit.empty() && !pct) ||
          (kZhIdUnits.count(zh_unit) > 0 && d.size() >= 3) ||
          (!next_letter.empty() && (d.size() >= 4 || d.back() != '0' || next_letter == "p" || next_letter == "i"))) {
        p.zh = ZhDigits(d);
      } else {
        p.zh = ZhCardinal(n, liang);
      }
      pieces.push_back(p);
      return;
    }
    if (code_like || d.size() > 18 || (d.size() > 1 && d[0] == '0')) {
      p.en = EnDigits(d);
    } else if (decade && (d.size() == 2 || d.size() == 4)) {
      p.en = SplitWs(EnDecade(ToInt(d)));
    } else if (!ord_sfx.empty()) {
      p.en = SplitWs(EnOrdinal(n));
    } else if (!next_letter.empty() && d.size() >= 3 && (d.size() >= 4 || d.back() != '0' || next_letter == "p" || next_letter == "i")) {
      p.en = (next_letter == "p" || next_letter == "i") ? EnCodeDigits(d) : EnDigits(d);
    } else if (d.size() == 4 && n >= 1000 && n <= 2999 && cur.empty() && ampm.empty() && !pct) {
      p.en = SplitWs(EnYear(ToInt(d)));
    } else {
      p.en = en_card(d);
    }
    pieces.push_back(p);
  };

  auto time_read = [&](const std::vector<std::string>& gs) {
    const int h = ToInt(gs[0]);
    const int mi = gs.size() > 1 ? ToInt(gs[1]) : 0;
    const int sec = gs.size() > 2 ? ToInt(gs[2]) : 0;
    NumPiece p;
    p.kind = 0;
    if (is_zh) {
      std::string z = ZhCardinal(static_cast<uint64_t>(h), false) + "点";
      if (mi == 0 && sec == 0) {
        z += "整";
      } else {
        if (mi) z += (mi >= 10 ? ZhCardinal(static_cast<uint64_t>(mi), false) : std::string("零") + kZhDigitsUtf8[mi]) + "分";
        if (sec) z += (sec >= 10 ? ZhCardinal(static_cast<uint64_t>(sec), false) : std::string("零") + kZhDigitsUtf8[sec]) + "秒";
      }
      p.zh = z;
    } else {
      p.en = EnTime(h, mi, sec, !ampm.empty());
    }
    pieces.push_back(p);
  };

  auto date_read = [&](std::vector<std::string> gs) {
    std::string year;
    if (gs.size() == 3 && gs[2].size() == 4 && gs[0].size() <= 2) {
      year = gs[2];
      gs.pop_back();  // 美式 MM/DD/YYYY
    } else if (gs.size() == 3 || (gs.size() == 2 && gs[0].size() == 4)) {
      year = gs[0];
      gs.erase(gs.begin());
    }
    NumPiece p;
    p.kind = 0;
    if (is_zh) {
      std::string z = (year.empty() ? std::string() : ZhDigits(year) + "年") +
                      ZhCardinal(std::stoull(gs[0]), false) + "月";
      if (gs.size() > 1) {
        z += ZhCardinal(std::stoull(gs[1]), false) + (zh_unit == "号" ? "号" : "日");
        unit_consumed = zh_unit == "日" || zh_unit == "号";
      }
      p.zh = z;
    } else {
      p.en.push_back(kEnMonths[ToInt(gs[0]) - 1]);
      if (gs.size() > 1) AppendWords(p.en, SplitWs(EnOrdinal(std::stoull(gs[1]))));
      if (!year.empty()) {
        const int ny = ToInt(year);
        AppendWords(p.en, SplitWs((ny >= 1000 && ny <= 2999) ? EnYear(ny) : EnCardinal(std::stoull(year))));
      }
    }
    pieces.push_back(p);
  };

  auto frac_read = [&](const std::vector<std::string>& gs) {
    const int a = ToInt(gs[0]), b = ToInt(gs[1]);
    NumPiece p;
    p.kind = 0;
    if (is_zh) {
      p.zh = ZhCardinal(static_cast<uint64_t>(b), false) + "分之" + ZhCardinal(static_cast<uint64_t>(a), false);
    } else if (a == 1 && b == 2) {
      p.en = {"one", "half"};
    } else if (a == 1 && b == 4) {
      p.en = {"one", "quarter"};
    } else if (b == 2 || b == 4) {
      p.en = en_card(gs[0]);
      p.en.push_back(b == 2 ? "halves" : "quarters");
    } else {
      p.en = en_card(gs[0]);
      std::vector<std::string> ord_words = SplitWs(EnOrdinal(static_cast<uint64_t>(b)));
      if (ord_words.size() > 1 && ord_words[0] == "one") {
        ord_words.erase(ord_words.begin());
      }
      if (!ord_words.empty()) {
        ord_words.back() += (a > 1 ? "s" : "");
        p.en.insert(p.en.end(), ord_words.begin(), ord_words.end());
      }
    }
    pieces.push_back(p);
  };

  auto ratio_read = [&](const std::vector<std::string>& gs) {
    for (size_t i = 0; i < gs.size(); ++i) {
      if (i) conn("比", {"to"});
      single(gs[i]);
    }
  };
  auto range_read = [&](const std::vector<std::string>& gs) {
    for (size_t i = 0; i < gs.size(); ++i) {
      if (i) conn("到", {"to"});
      single(gs[i]);
    }
  };
  auto two_digit_ok = [&](const std::string& g) { return g.size() == 2 && ToInt(g) <= 59; };
  auto is_1_12 = [&](const std::string& g) { const int v = ToInt(g); return v >= 1 && v <= 12; };
  auto is_us_phone = [&]() {
    if (is_zh || pct || !cur.empty() || !temp.empty() || !ampm.empty()) return false;
    if (!std::all_of(seps.begin(), seps.end(), [](char32_t c) { return c == U'-'; })) return false;
    if (groups.size() == 2) return groups[0].size() == 3 && groups[1].size() == 4;
    if (groups.size() == 3) return groups[0].size() == 3 && groups[1].size() == 3 && groups[2].size() == 4;
    if (groups.size() == 4) return groups[0].size() == 1 && groups[1].size() == 3 && groups[2].size() == 3 && groups[3].size() == 4;
    return false;
  };
  auto is_frac_denom = [&](int v) {
    return (v >= 2 && v <= 12) || v == 16 || v == 20 || v == 32 || v == 64 || v == 100 || v == 1000;
  };

  if (seps.empty()) {
    single(groups[0]);
  } else if (std::all_of(seps.begin(), seps.end(), [](char32_t c) { return c == U','; })) {
    const bool complete = groups[0].size() >= 1 && groups[0].size() <= 3 &&
                          std::all_of(groups.begin() + 1, groups.end(), [](const std::string& g) { return g.size() == 3; });
    if (complete) {
      std::string joined;
      for (const auto& g : groups) joined += g;
      plain(joined);
    } else if (!final) {
      std::vector<std::string> full(groups.begin(), groups.end() - 1);
      if (full.size() >= 2 && std::all_of(full.begin() + 1, full.end(), [](const std::string& g) { return g.size() == 3; })) {
        std::string joined;
        for (const auto& g : full) joined += g;
        plain(joined);
      } else {
        single(full[0]);
      }
      trailing = 0;  // 流式：未写满的最后一段与逗号先不读
    } else {
      for (size_t i = 0; i < groups.size(); ++i) {
        if (i) pieces.push_back({2, "", {}, U','});
        single(groups[i]);
      }
    }
  } else if (seps.size() == 1 && seps[0] == U'.' && groups.size() == 2) {
    if (!cur.empty() && groups[1].size() == 2 && !is_zh) {
      cents = groups[1];
      NumPiece p;
      p.kind = 0;
      p.en = SplitWs(EnCardinal(SafeStoull(groups[0])));
      pieces.push_back(p);
    } else {
      plain(groups[0]);
      conn("点", {"point"});
      NumPiece p;
      p.kind = 0;
      p.zh = ZhDigits(groups[1]);
      p.en = EnDigits(groups[1]);
      pieces.push_back(p);
    }
  } else if (std::all_of(seps.begin(), seps.end(), [](char32_t c) { return c == U'.'; })) {  // 版本号 1.2.3
    plain(groups[0]);
    for (size_t i = 1; i < groups.size(); ++i) {
      conn("点", {"point"});
      NumPiece p;
      p.kind = 0;
      p.zh = ZhDigits(groups[i]);
      p.en = EnDigits(groups[i]);
      pieces.push_back(p);
    }
  } else if (std::all_of(seps.begin(), seps.end(), [](char32_t c) { return c == U':'; }) &&
             (groups.size() == 2 || groups.size() == 3)) {
    const std::string& h = groups[0];
    bool ok = h.size() >= 1 && h.size() <= 2 && ToInt(h) <= 23 &&
              std::all_of(groups.begin() + 1, groups.end(), two_digit_ok);
    if (!ok && !final && groups.size() == 2 && groups[1].size() == 1 && h.size() <= 2 && ToInt(h) <= 23) {
      ok = true;  // 流式：分钟数还没写完
    }
    if (ok && !(!ampm.empty() && ToInt(h) > 12)) {
      time_read(groups);
    } else if (groups.size() == 2) {
      ratio_read(groups);
    } else {
      for (size_t i = 0; i < groups.size(); ++i) {
        if (i) pieces.push_back({2, "", {}, U':'});
        single(groups[i]);
      }
    }
  } else if (is_us_phone()) {
    for (size_t i = 0; i < groups.size(); ++i) {
      if (i) pieces.push_back({2, "", {}, U','});
      NumPiece p;
      p.kind = 0;
      p.en = EnDigits(groups[i]);
      pieces.push_back(p);
    }
  } else if (SameSep(seps) && (seps[0] == U'-' || seps[0] == U'/') && (groups.size() == 2 || groups.size() == 3)) {
    const char32_t sp = seps[0];
    bool is_date = false;
    if (groups.size() == 3) {
      const std::string& g0 = groups[0];
      const std::string& g1 = groups[1];
      const std::string& g2 = groups[2];
      if (g0.size() == 4 && ToInt(g0) >= 1000 && ToInt(g0) <= 2999 && is_1_12(g1) && ToInt(g2) >= 1 && ToInt(g2) <= 31) {
        is_date = true;
      } else if (!is_zh && g2.size() == 4 && ToInt(g2) >= 1000 && ToInt(g2) <= 2999 && is_1_12(g0) && ToInt(g1) >= 1 && ToInt(g1) <= 31) {
        is_date = true;  // 美式日期 MM/DD/YYYY 或 MM-DD-YYYY
      }
    } else if (!(pct || !cur.empty() || !temp.empty() || !ampm.empty())) {  // 带百分比 / 货币 / 温度的是数量
      const std::string& a = groups[0];
      const std::string& b = groups[1];
      if (a.size() == 4 && ToInt(a) >= 1000 && ToInt(a) <= 2999 && is_1_12(b)) {
        is_date = true;  // 2026-11 / 2026/11
      } else if (sp == U'/') {
        is_date = is_1_12(a) && ToInt(b) >= 1 && ToInt(b) <= 31 && (ToInt(b) > 12 || zh_unit == "日" || zh_unit == "号");
      } else {
        is_date = is_1_12(a) && ToInt(b) >= 1 && ToInt(b) <= 31 && (zh_unit == "日" || zh_unit == "号");  // "11-30号"
      }
    }
    if (is_date) {
      date_read(groups);
    } else if (sp == U'/' && groups.size() == 2 && is_1_12(groups[0]) && is_frac_denom(ToInt(groups[1]))) {
      frac_read(groups);
    } else if (sp == U'/') {
      ratio_read(groups);
    } else {
      range_read(groups);
    }
  } else {
    for (size_t i = 0; i < groups.size(); ++i) {
      if (i && (seps[i - 1] == U'.' || seps[i - 1] == U',' || seps[i - 1] == U':')) {
        pieces.push_back({2, "", {}, seps[i - 1]});
      }
      single(groups[i]);
    }
  }

  if (trailing != 0 && final && (trailing == U'.' || trailing == U',' || trailing == U':')) {
    pieces.push_back({2, "", {}, trailing});
  }

  // ---- 前后缀组装 ----
  std::vector<std::string> pre_zh, pre_en;
  if (sign == "neg") {
    pre_zh.push_back("负");
    pre_en.push_back("minus");
  } else if (sign == "pos") {
    pre_zh.push_back("加");
    pre_en.push_back("plus");
  } else if (sign == "pm") {
    pre_zh.push_back("正负");
    pre_en = {"plus", "or", "minus"};
  }
  if (!ord_sfx.empty() && is_zh) pre_zh.push_back("第");  // 中文语境里的 "3rd" -> "第三"
  if (pct && is_zh) pre_zh.push_back("百分之");
  int last_num = -1;
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (pieces[i].kind != 2) last_num = static_cast<int>(i);
  }
  for (size_t i = 0; i < pieces.size(); ++i) {
    const NumPiece& p = pieces[i];
    if (p.kind == 2) {
      push_punct(p.punct);
      continue;
    }
    std::string zh = p.zh;
    std::vector<std::string> en = p.en;
    if (static_cast<int>(i) == last_num) {
      if (is_zh) {
        zh += unit_consumed ? "" : zh_unit;
        auto tt = kZhTemp.find(temp);
        if (tt != kZhTemp.end()) zh += tt->second;
        auto cc = kZhCur.find(cur);
        if (cc != kZhCur.end()) zh += cc->second;
      } else {
        if (!cents.empty()) {
          const uint64_t iv = SafeStoull(groups[0]);
          const uint64_t cv = SafeStoull(cents);
          if (cv == 0) {
            en.push_back(cur + (iv == 1 ? "" : "s"));
          } else if (iv == 0) {
            en = SplitWs(EnCardinal(cv));
            en.push_back(cv == 1 ? "cent" : "cents");
          } else {
            en.push_back(cur + (iv == 1 ? "" : "s"));
            AppendWords(en, SplitWs(EnCardinal(cv)));
            en.push_back(cv == 1 ? "cent" : "cents");
          }
        } else if (!cur.empty()) {
          std::string digits;
          for (const auto& g : groups) {
            for (char c : g) {
              if (IsDigitByte(c)) digits += c;
            }
          }
          const uint64_t iv = SafeStoull(digits);
          en.push_back(cur + ((iv == 1 || cur == "yuan") ? "" : "s"));
        }
        if (pct) en.push_back("percent");
        if (temp == "c") {
          en.push_back("degrees");
          en.push_back("celsius");
        } else if (temp == "f") {
          en.push_back("degrees");
          en.push_back("fahrenheit");
        } else if (temp == "deg") {
          en.push_back("degrees");
        }
        if (!ampm.empty()) {
          en.push_back(ampm.substr(0, 1));
          en.push_back(ampm.substr(1, 1));
        }
      }
    }
    if (is_zh) {
      for (const auto& x : pre_zh) add(x);
      add(zh);
    } else {
      for (const auto& x : pre_en) add(x);
      add_words(en);
    }
    pre_zh.clear();
    pre_en.clear();
  }
  flush();
  return items;
}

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
    case U'。': return U'.';
    case U'？': return U'?';
    case U'！': return U'!';
    case U'；': return U';';
    case U'：': return U':';
    case U'、': return U',';
    case U'—': return U',';   // 破折号按停顿处理
    case U'…': return U'.';
    case U'−': case U'–': case U'―': return U'-';  // 各种横线统一为连字符
    case U'’': case U'‘': return U'\'';
    case U'¥': return U'￥';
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
  if (vocab.size() > 0xFFFF) {
    throw std::runtime_error("LexiconFrontend: vocab must have at most 65535 tokens");
  }
  vocab_ = vocab;
  pad_id_ = TokenId("<pad>");
  bos_id_ = TokenId("<bos>");
  eos_id_ = TokenId("<eos>");
  unk_id_ = TokenId("<unk>");
  default_lang_.clear();
  for (char c : default_lang) {
    default_lang_.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (default_lang_.empty()) default_lang_ = "bilingual";

  zh_chars_.clear();
  syl_pool_.clear();
  zh_keys_.clear();
  zh_words_.clear();
  zh_ovr_.clear();
  zh_prefixes_.clear();
  en_keys_.clear();
  en_words_.clear();
  en_ids_.clear();
  max_word_len_ = 2;

  // Build-time interning of pinyin syllables; only syl_pool_ survives Load().
  std::unordered_map<std::string, uint32_t> syl_ids;
  auto intern_syl = [&](const std::string& syl) -> uint32_t {
    auto it = syl_ids.find(syl);
    if (it != syl_ids.end()) return it->second;
    syl_ids.emplace(syl, static_cast<uint32_t>(syl_pool_.size()));
    syl_pool_.push_back(syl);
    return static_cast<uint32_t>(syl_pool_.size() - 1);
  };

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
        zh_chars_.push_back({cps[0], fr, intern_syl(py)});
        total_freq += static_cast<double>(fr);
      }
      std::stable_sort(zh_chars_.begin(), zh_chars_.end(),
                       [](const ZhChar& a, const ZhChar& b) { return a.cp < b.cp; });
      KeepLastPerKey(zh_chars_, [](const ZhChar& e) { return e.cp; });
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
        if (w.size() > 0xFFFF) continue;  // key_len is 16-bit
        int32_t fr = 1;
        ZhWord entry{};
        entry.ovr_off = static_cast<uint32_t>(zh_ovr_.size());
        if (t2 == std::string::npos) {
          fr = std::max(1, std::stoi(line.substr(t1 + 1)));
        } else {
          fr = std::max(1, std::stoi(line.substr(t1 + 1, t2 - t1 - 1)));
          std::istringstream iss(line.substr(t2 + 1));
          std::string p;
          while (iss >> p) zh_ovr_.push_back(intern_syl(p));
        }
        entry.freq = fr;
        total_freq += static_cast<double>(fr);

        auto cps = DecodeUtf8(w);
        if (cps.size() > max_word_len_) max_word_len_ = cps.size();
        entry.key_off = static_cast<uint32_t>(zh_keys_.size());
        entry.key_len = static_cast<uint16_t>(w.size());
        entry.n_ovr = static_cast<uint16_t>(zh_ovr_.size() - entry.ovr_off);
        zh_keys_ += w;
        zh_words_.push_back(entry);
      }
      auto key_of = [&](const ZhWord& e) {
        return std::string_view(zh_keys_.data() + e.key_off, e.key_len);
      };
      std::stable_sort(zh_words_.begin(), zh_words_.end(),
                       [&](const ZhWord& a, const ZhWord& b) { return key_of(a) < key_of(b); });
      KeepLastPerKey(zh_words_, key_of);
      zh_keys_.shrink_to_fit();
      zh_ovr_.shrink_to_fit();

      // Prefix index for the DAG segmenter: every UTF-8 prefix of every word, the word itself
      // included. Each prefix is a (offset, length) into zh_keys_, so no bytes are duplicated.
      auto ref_of = [&](const KeyRef& r) {
        return std::string_view(zh_keys_.data() + r.off, r.len);
      };
      for (const ZhWord& e : zh_words_) {
        std::string_view key = key_of(e);
        for (size_t k = 0; k < key.size();) {
          ++k;
          while (k < key.size() && (static_cast<unsigned char>(key[k]) & 0xC0) == 0x80) ++k;
          zh_prefixes_.push_back({e.key_off, static_cast<uint16_t>(k)});
        }
      }
      std::sort(zh_prefixes_.begin(), zh_prefixes_.end(),
                [&](const KeyRef& a, const KeyRef& b) { return ref_of(a) < ref_of(b); });
      zh_prefixes_.erase(std::unique(zh_prefixes_.begin(), zh_prefixes_.end(),
                                     [&](const KeyRef& a, const KeyRef& b) { return ref_of(a) == ref_of(b); }),
                         zh_prefixes_.end());
      zh_prefixes_.shrink_to_fit();
    }
  }

  log_total_freq_ = std::log(std::max(total_freq, 1.0));
  syl_pool_.shrink_to_fit();

  // 3. Load en_words.tsv (CMUdict) then en_extra.tsv (curated overrides); both optional
  for (const char* fn : {"en_words.tsv", "en_extra.tsv"}) {
    std::ifstream ifs(JoinPath(lexicon_dir, fn));
    if (!ifs.is_open()) continue;
    has_en = true;
    std::string line;
    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      auto t1 = line.find('\t');
      if (t1 == std::string::npos || t1 == 0) continue;
      std::istringstream iss(line.substr(t1 + 1));
      std::string p;
      std::vector<uint16_t> ids;
      while (iss >> p) {
        std::string tok = "en_" + p;
        auto it = tok2id_.find(tok);
        if (it != tok2id_.end()) ids.push_back(static_cast<uint16_t>(it->second));
      }
      std::string w = LowerAscii(line.substr(0, t1));
      if (ids.empty() || w.size() > 0xFFFF) continue;  // key_len is 16-bit
      en_words_.push_back({static_cast<uint32_t>(en_keys_.size()), static_cast<uint32_t>(en_ids_.size()),
                           static_cast<uint16_t>(w.size()), static_cast<uint16_t>(ids.size())});
      en_keys_ += w;
      en_ids_.insert(en_ids_.end(), ids.begin(), ids.end());
    }
  }
  {
    auto key_of = [&](const EnWord& e) {
      return std::string_view(en_keys_.data() + e.key_off, e.key_len);
    };
    std::stable_sort(en_words_.begin(), en_words_.end(),
                     [&](const EnWord& a, const EnWord& b) { return key_of(a) < key_of(b); });
    KeepLastPerKey(en_words_, key_of);
    en_keys_.shrink_to_fit();
    en_ids_.shrink_to_fit();
  }

  has_zh_ = has_zh_chars && has_zh_words;
  if (!has_zh_ && !has_en) {
    throw std::runtime_error(
        "Failed to open Chinese (zh_chars.tsv/zh_words.tsv) or English (en_words.tsv) lexicon in: " +
        lexicon_dir);
  }
  if (default_lang_ == "bilingual" || default_lang_ == "auto") {
    if (has_en && !has_zh_) {
      default_lang_ = "en";
    } else if (has_zh_ && !has_en) {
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

const LexiconFrontend::ZhChar* LexiconFrontend::FindZhChar(char32_t cp) const {
  auto it = std::lower_bound(zh_chars_.begin(), zh_chars_.end(), cp,
                             [](const ZhChar& e, char32_t c) { return e.cp < c; });
  return (it != zh_chars_.end() && it->cp == cp) ? &*it : nullptr;
}

const LexiconFrontend::ZhWord* LexiconFrontend::FindZhWord(std::string_view w) const {
  return FindByKey(zh_words_, zh_keys_, w);
}

bool LexiconFrontend::HasZhPrefix(std::string_view w) const {
  auto it = std::lower_bound(zh_prefixes_.begin(), zh_prefixes_.end(), w,
                             [&](const KeyRef& r, std::string_view k) {
                               return std::string_view(zh_keys_.data() + r.off, r.len) < k;
                             });
  return it != zh_prefixes_.end() &&
         std::string_view(zh_keys_.data() + it->off, it->len) == w;
}

bool LexiconFrontend::EnWordsGet(std::string_view w, std::vector<std::string>& phonemes) const {
  const EnWord* e = FindByKey(en_words_, en_keys_, w);
  if (!e) return false;
  phonemes.clear();
  phonemes.reserve(e->n_ids);
  for (uint32_t i = 0; i < e->n_ids; ++i) phonemes.push_back(vocab_[en_ids_[e->ids_off + i]]);
  return true;
}

bool LexiconFrontend::EnWordsAppend(std::string_view w, std::vector<std::string>& phonemes) const {
  const EnWord* e = FindByKey(en_words_, en_keys_, w);
  if (!e) return false;
  phonemes.reserve(phonemes.size() + e->n_ids);
  for (uint32_t i = 0; i < e->n_ids; ++i) phonemes.push_back(vocab_[en_ids_[e->ids_off + i]]);
  return true;
}

bool LexiconFrontend::HasEnWord(std::string_view w) const {
  return FindByKey(en_words_, en_keys_, w) != nullptr;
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
    const ZhChar* zc = FindZhChar(chars[idx]);
    double ch_fr = zc ? static_cast<double>(zc->freq) : 1.0;
    double best = std::log(ch_fr) - log_total_freq_ + dp[idx + 1];
    size_t best_end = idx + 1;

    std::string cand = EncodeUtf8Char(chars[idx]);
    const size_t lim = std::min(n, idx + max_word_len_);
    for (size_t j = idx + 1; j < lim; ++j) {
      cand += EncodeUtf8Char(chars[j]);
      if (!HasZhPrefix(cand)) break;
      const ZhWord* zw = FindZhWord(cand);
      if (zw) {
        double score =
            std::log(static_cast<double>(zw->freq)) - log_total_freq_ +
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
  } else if ((ini == "j" || ini == "q" || ini == "x") &&
             (body == "u" || body == "ue" || body == "uan" || body == "un")) {
    // 与 Python 侧一致：只有 u/ue/uan/un 才改写成 ü 系列，iu/ui/un 等仍走下面的缩写还原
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
      const ZhWord* zw = FindZhWord(w);
      if (zw && zw->n_ovr == (s1 - s0)) {
        for (size_t k = 0; k < s1 - s0; ++k) {
          raw_pys[s0 + k] = syl_pool_[zh_ovr_[zw->ovr_off + k]];
        }
        filled = true;
      }
    }
    if (!filled) {
      for (size_t k = s0; k < s1; ++k) {
        const ZhChar* zc = FindZhChar(chars[k]);
        raw_pys[k] = zc ? syl_pool_[zc->py_id] : "";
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

// ------------------------------------------------------------------
// 英文
// ------------------------------------------------------------------
void LexiconFrontend::EnPush(std::vector<std::string>& phs, const std::string& arpabets) const {
  std::istringstream iss(arpabets);
  std::string p;
  while (iss >> p) {
    std::string tok = "en_" + p;
    if (tok2id_.count(tok) > 0) phs.push_back(std::move(tok));
  }
}

void LexiconFrontend::EnLettersPhonemes(const std::string& s, std::vector<std::string>& phs) const {
  for (char c : s) {
    if (!std::isalpha(static_cast<unsigned char>(c))) continue;
    auto it = kEnLetterNames.find(std::string(1, static_cast<char>(std::tolower(static_cast<unsigned char>(c)))));
    if (it != kEnLetterNames.end()) EnPush(phs, it->second);
  }
}

void LexiconFrontend::EnAppendS(std::vector<std::string>& phs, bool stressed_hiz) const {
  const std::string last = phs.empty() ? std::string() : phs.back();
  if (kEnSibilantPhs.count(last) > 0) {
    EnPush(phs, stressed_hiz ? "IH1 Z" : "IH0 Z");
  } else if (kEnVoicelessPhs.count(last) > 0) {
    EnPush(phs, "S");
  } else {
    EnPush(phs, "Z");
  }
}

void LexiconFrontend::EnAppendEd(std::vector<std::string>& phs) const {
  const std::string last = phs.empty() ? std::string() : phs.back();
  if (last == "en_T" || last == "en_D") {
    EnPush(phs, "IH0 D");
  } else if (kEnVoicelessPhs.count(last) > 0 || last == "en_S" || last == "en_SH" || last == "en_CH") {
    EnPush(phs, "T");
  } else {
    EnPush(phs, "D");
  }
}

bool LexiconFrontend::EnLookup(const std::string& w, std::vector<std::string>& phs) const {
  // 整词 / 孤立单字母 / 所有格 / 粘着形式 / 连字符复合词查词典；命中返回 true 并追加音素
  if (EnWordsAppend(w, phs)) return true;
  if (w.size() == 1 && std::isalpha(static_cast<unsigned char>(w[0])) && w != "a") {
    EnLettersPhonemes(w, phs);  // "a" 冠词由调用方按大小写区分
    return true;
  }
  if (w.size() > 1 && w.back() == '\'') {
    if (EnWordsAppend(std::string_view(w).substr(0, w.size() - 1), phs)) return true;
  }
  auto apos = w.rfind('\'');
  if (apos != std::string::npos && apos > 0) {
    const std::string stem = w.substr(0, apos);
    const std::string cl = w.substr(apos + 1);
    std::vector<std::string> stem_phs;
    if (!stem.empty() && EnWordsGet(stem, stem_phs)) {
      auto cit = kEnClitics.find(cl);
      if (cit != kEnClitics.end()) {
        AppendWords(phs, stem_phs);
        EnPush(phs, cit->second);
        return true;
      }
      if (cl == "s") {
        AppendWords(phs, stem_phs);
        const bool hiz = EndsWith(stem, "s") || EndsWith(stem, "x") || EndsWith(stem, "z") ||
                         EndsWith(stem, "ch") || EndsWith(stem, "sh") ||
                         (!phs.empty() && kEnSibilantPhs.count(phs.back()) > 0);
        if (hiz) {
          EnPush(phs, "IH1 Z");
        } else {
          EnAppendS(phs, true);
        }
        return true;
      }
    }
  }
  if (w.find('-') != std::string::npos) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (;;) {
      size_t e = w.find('-', start);
      std::string part = w.substr(start, e == std::string::npos ? std::string::npos : e - start);
      if (!part.empty()) {
        std::vector<std::string> sub;
        if (!EnLookup(part, sub)) {
          if (!IsAsciiAlphaStr(part)) return false;
          sub.clear();
          EnPart(part, sub);
        }
        AppendWords(parts, sub);
      }
      if (e == std::string::npos) break;
      start = e + 1;
    }
    if (parts.empty()) return false;
    AppendWords(phs, parts);
    return true;
  }
  return false;
}

bool LexiconFrontend::EnSuffixPhonemes(const std::string& w, std::vector<std::string>& out) const {
  if (w.size() < 4 || !IsAsciiAlphaStr(w)) return false;
  auto stem_lookup = [&](const std::string& stem, bool allow_e, bool allow_dedup, bool allow_y,
                         std::vector<std::string>& base) -> bool {
    if (stem.size() < 2) return false;
    if (EnWordsGet(stem, base)) return true;
    if (allow_e && EnWordsGet(stem + "e", base)) return true;
    if (allow_dedup && stem.size() >= 3 && stem[stem.size() - 1] == stem[stem.size() - 2] &&
        EnWordsGet(stem.substr(0, stem.size() - 1), base)) {
      return true;
    }
    if (allow_y && stem.size() >= 3 && stem.back() == 'i' &&
        EnWordsGet(stem.substr(0, stem.size() - 1) + "y", base)) {
      return true;
    }
    return false;
  };
  struct SfxRule { const char* sfx; const char* arpa; bool allow_e; bool allow_dedup; bool allow_y; };
  static const SfxRule kRules[] = {
      {"ization", "AH0 Z EY1 SH AH0 N", true, false, false},
      {"isation", "AH0 Z EY1 SH AH0 N", true, false, false},
      {"izing", "AY2 Z IH0 NG", true, false, false},
      {"ising", "AY2 Z IH0 NG", true, false, false},
      {"ized", "AY2 Z D", true, false, false},
      {"ised", "AY2 Z D", true, false, false},
      {"ize", "AY2 Z", true, false, false},
      {"ise", "AY2 Z", true, false, false},
      {"ation", "EY1 SH AH0 N", true, false, false},
      {"ingly", "IH0 NG L IY0", true, true, false},
      {"iness", "IY0 N AH0 S", false, false, false},
      {"able", "AH0 B AH0 L", true, true, true},
      {"ible", "AH0 B AH0 L", true, false, false},
      {"ment", "M AH0 N T", true, false, true},
      {"ness", "N AH0 S", true, false, true},
      {"less", "L AH0 S", true, false, true},
      {"ful", "F AH0 L", true, false, true},
      {"ing", "IH0 NG", true, true, false},
      {"ers", "ER0 Z", true, true, true},
      {"est", "AH0 S T", true, true, true},
      {"ity", "AH0 T IY0", true, false, false},
      {"ies", "IY0 Z", false, false, false},
      {"ed", nullptr, true, true, true},
      {"er", "ER0", true, true, true},
      {"ly", "L IY0", true, false, true},
      {"es", nullptr, true, false, false},
      {"al", "AH0 L", true, false, false},
      {"s", nullptr, false, false, false},
  };
  for (const auto& r : kRules) {
    const std::string sfx(r.sfx);
    if (!EndsWith(w, sfx)) continue;
    const std::string stem = w.substr(0, w.size() - sfx.size());
    if (stem.size() < 2) continue;
    if (sfx == "ies" || sfx == "iness") {
      if (EnWordsGet(stem + "y", out)) {
        if (!out.empty() && (out.back() == "en_IY0" || out.back() == "en_IY1" || out.back() == "en_IH0")) {
          out.pop_back();
        }
        EnPush(out, r.arpa);
        return true;
      }
      continue;
    }
    std::vector<std::string> base;
    if (!stem_lookup(stem, r.allow_e, r.allow_dedup, r.allow_y, base)) continue;
    if (sfx == "ed") {
      EnAppendEd(base);
    } else if (sfx == "s" || sfx == "es") {
      EnAppendS(base, false);
    } else {
      EnPush(base, r.arpa);
    }
    out = std::move(base);
    return true;
  }
  return false;
}

bool LexiconFrontend::EnMorphPhonemes(const std::string& w, std::vector<std::string>& out) const {
  if (EnSuffixPhonemes(w, out)) return true;
  static const std::pair<const char*, const char*> kPrefixes[] = {
      {"pseudo", "S UW1 D OW0"},   {"hyper", "HH AY1 P ER0"},  {"super", "S UW1 P ER0"},
      {"inter", "IH2 N T ER0"},    {"under", "AH1 N D ER0"},   {"multi", "M AH1 L T IY0"},
      {"micro", "M AY1 K R OW2"},  {"macro", "M AE1 K R OW2"}, {"trans", "T R AE1 N Z"},
      {"cyber", "S AY1 B ER0"},    {"auto", "AO1 T OW0"},      {"over", "OW1 V ER0"},
      {"anti", "AE1 N T IY0"},     {"semi", "S EH1 M IY0"},    {"tele", "T EH1 L AH0"},
      {"meta", "M EH1 T AH0"},     {"mono", "M AA1 N OW0"},    {"pre", "P R IY1"},
      {"non", "N AA1 N"},          {"sub", "S AH1 B"},         {"mis", "M IH0 S"},
      {"dis", "D IH0 S"},          {"bio", "B AY1 OW0"},       {"geo", "JH IY1 OW0"},
      {"tri", "T R AY1"},          {"un", "AH2 N"},            {"re", "R IY1"},
      {"de", "D IY0"},             {"co", "K OW1"},            {"bi", "B AY1"},
  };
  for (const auto& kv : kPrefixes) {
    const std::string pfx(kv.first);
    if (w.size() >= pfx.size() + 3 && w.compare(0, pfx.size(), pfx) == 0) {
      const std::string rest = w.substr(pfx.size());
      std::vector<std::string> tail;
      const bool ok = EnWordsGet(rest, tail) || EnSuffixPhonemes(rest, tail);
      if (ok && !tail.empty()) {
        out.clear();
        EnPush(out, kv.second);
        AppendWords(out, tail);
        return true;
      }
    }
  }
  return false;
}

bool LexiconFrontend::EnLtsPhonemes(const std::string& w, std::vector<std::string>& out) const {
  const size_t n = w.size();
  if (n < 3 || !IsAsciiAlphaStr(w)) return false;
  auto is_v = [](char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u'; };
  bool has_v = false;
  for (char c : w) { if (is_v(c)) { has_v = true; break; } }
  if (!has_v) return false;

  std::vector<std::string> arpa;
  std::vector<size_t> vowel_pos;
  size_t i = 0;
  auto starts_with_at = [&](const char* pat) {
    const size_t pl = std::strlen(pat);
    return i + pl <= n && w.compare(i, pl, pat) == 0;
  };
  while (i < n) {
    if (starts_with_at("tion")) { arpa.insert(arpa.end(), {"SH", "AH0", "N"}); vowel_pos.push_back(arpa.size() - 2); i += 4; continue; }
    if (starts_with_at("sion")) { arpa.insert(arpa.end(), {"ZH", "AH0", "N"}); vowel_pos.push_back(arpa.size() - 2); i += 4; continue; }
    if (starts_with_at("ough")) { arpa.push_back("OW0"); vowel_pos.push_back(arpa.size() - 1); i += 4; continue; }
    if (starts_with_at("eigh")) { arpa.push_back("EY0"); vowel_pos.push_back(arpa.size() - 1); i += 4; continue; }
    if (starts_with_at("augh")) { arpa.push_back("AO0"); vowel_pos.push_back(arpa.size() - 1); i += 4; continue; }
    if (starts_with_at("tch")) { arpa.push_back("CH"); i += 3; continue; }
    if (starts_with_at("dge")) { arpa.push_back("JH"); i += 3; continue; }
    if (starts_with_at("igh")) { arpa.push_back("AY0"); vowel_pos.push_back(arpa.size() - 1); i += 3; continue; }
    if (i + 1 < n) {
      const std::string dig = w.substr(i, 2);
      if (dig == "ch") { arpa.push_back("CH"); i += 2; continue; }
      if (dig == "sh") { arpa.push_back("SH"); i += 2; continue; }
      if (dig == "th") { arpa.push_back("TH"); i += 2; continue; }
      if (dig == "ph") { arpa.push_back("F"); i += 2; continue; }
      if (dig == "wh") { arpa.push_back("W"); i += 2; continue; }
      if (dig == "ng") { arpa.push_back("NG"); i += 2; continue; }
      if (dig == "ck") { arpa.push_back("K"); i += 2; continue; }
      if (dig == "qu") { arpa.push_back("K"); arpa.push_back("W"); i += 2; continue; }
      if (i == 0 && (dig == "kn" || dig == "gn")) { arpa.push_back("N"); i += 2; continue; }
      if (i == 0 && dig == "wr") { arpa.push_back("R"); i += 2; continue; }
      if (dig == "gh") { if (i == 0) arpa.push_back("G"); i += 2; continue; }
      if (dig == "ee" || dig == "ea" || dig == "ie") { arpa.push_back("IY0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "oo" || dig == "ew" || dig == "eu" || dig == "uu") { arpa.push_back("UW0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "ou") { arpa.push_back("AW0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "ow") { arpa.push_back("OW0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "ai" || dig == "ay" || dig == "ei") { arpa.push_back("EY0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "ey") { arpa.push_back("IY0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "oi" || dig == "oy") { arpa.push_back("OY0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "au" || dig == "aw") { arpa.push_back("AO0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "oa") { arpa.push_back("OW0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "ar" && (i + 2 >= n || !is_v(w[i + 2]))) { arpa.push_back("AA0"); arpa.push_back("R"); vowel_pos.push_back(arpa.size() - 2); i += 2; continue; }
      if ((dig == "er" || dig == "ir" || dig == "ur") && (i + 2 >= n || !is_v(w[i + 2]))) { arpa.push_back("ER0"); vowel_pos.push_back(arpa.size() - 1); i += 2; continue; }
      if (dig == "or" && (i + 2 >= n || !is_v(w[i + 2]))) { arpa.push_back("AO0"); arpa.push_back("R"); vowel_pos.push_back(arpa.size() - 2); i += 2; continue; }
      if (dig[0] == dig[1] && !is_v(dig[0])) {
        if (dig == "cc" && i + 2 < n && (w[i + 2] == 'e' || w[i + 2] == 'i' || w[i + 2] == 'y')) {
          arpa.push_back("K"); arpa.push_back("S"); i += 2; continue;
        }
        i += 1; continue;
      }
    }
    const char ch = w[i];
    const char nxt = (i + 1 < n) ? w[i + 1] : '\0';
    if (ch == 'e' && i == n - 1 && !vowel_pos.empty()) {
      const size_t vp = vowel_pos.back();
      if (arpa.size() - 1 - vp == 1) {
        if (arpa[vp] == "AE0") arpa[vp] = "EY0";
        else if (arpa[vp] == "EH0") arpa[vp] = "IY0";
        else if (arpa[vp] == "IH0") arpa[vp] = "AY0";
        else if (arpa[vp] == "AA0") arpa[vp] = "OW0";
        else if (arpa[vp] == "AH0") arpa[vp] = "UW0";
      }
      i += 1;
      continue;
    }
    if (is_v(ch)) {
      const bool open_syl = (i + 2 < n && !is_v(nxt) && is_v(w[i + 2])) || (i == n - 1);
      if (ch == 'a') arpa.push_back((open_syl && i < n - 1) ? "EY0" : (i == n - 1 ? "AH0" : "AE0"));
      else if (ch == 'e') arpa.push_back(open_syl ? "IY0" : "EH0");
      else if (ch == 'i') arpa.push_back(i == n - 1 ? "IY0" : ((open_syl && i == 0) ? "AY0" : "IH0"));
      else if (ch == 'o') arpa.push_back(open_syl ? "OW0" : "AA0");
      else arpa.push_back(open_syl ? "UW0" : "AH0");
      vowel_pos.push_back(arpa.size() - 1);
    } else if (ch == 'y') {
      if (i == 0) arpa.push_back("Y");
      else if (i == n - 1) { arpa.push_back("IY0"); vowel_pos.push_back(arpa.size() - 1); }
      else { arpa.push_back("IH0"); vowel_pos.push_back(arpa.size() - 1); }
    } else if (ch == 'c') {
      arpa.push_back((nxt == 'e' || nxt == 'i' || nxt == 'y') ? "S" : "K");
    } else if (ch == 'g') {
      arpa.push_back((nxt == 'e' || nxt == 'i' || nxt == 'y') ? "JH" : "G");
    } else if (ch == 'x') {
      if (i == 0) arpa.push_back("Z");
      else { arpa.push_back("K"); arpa.push_back("S"); }
    } else {
      switch (ch) {
        case 'b': arpa.push_back("B"); break;
        case 'd': arpa.push_back("D"); break;
        case 'f': arpa.push_back("F"); break;
        case 'h': arpa.push_back("HH"); break;
        case 'j': arpa.push_back("JH"); break;
        case 'k': arpa.push_back("K"); break;
        case 'l': arpa.push_back("L"); break;
        case 'm': arpa.push_back("M"); break;
        case 'n': arpa.push_back("N"); break;
        case 'p': arpa.push_back("P"); break;
        case 'q': arpa.push_back("K"); break;
        case 'r': arpa.push_back("R"); break;
        case 's': arpa.push_back("S"); break;
        case 't': arpa.push_back("T"); break;
        case 'v': arpa.push_back("V"); break;
        case 'w': arpa.push_back("W"); break;
        case 'z': arpa.push_back("Z"); break;
        default: break;
      }
    }
    i += 1;
  }
  if (arpa.empty() || vowel_pos.empty()) return false;
  std::string& fv = arpa[vowel_pos[0]];
  if (!fv.empty() && fv.back() == '0') fv.back() = '1';
  out.clear();
  for (const auto& p : arpa) EnPush(out, p);
  return !out.empty();
}

bool LexiconFrontend::EnCompoundSplit(const std::string& w, std::vector<std::string>& out) const {
  // OOV 小写词按词典词切成 2 段（仅当两段都在词典内且各 >=3 字母）
  const size_t n = w.size();
  if (n < 6 || !IsAsciiAlphaStr(w)) return false;
  bool found = false;
  std::string best_a, best_b;
  for (size_t k = 3; k < n - 2; ++k) {
    const std::string a = w.substr(0, k), b = w.substr(k);
    if (HasEnWord(a) && HasEnWord(b)) {
      if (!found || k > best_a.size()) {
        best_a = a;
        best_b = b;
        found = true;
      }
    }
  }
  if (!found) return false;
  out = {best_a, best_b};
  return true;
}

void LexiconFrontend::EnPart(const std::string& part, std::vector<std::string>& phs) const {
  // 复合词 / 驼峰切分出的一段：词典 -> 词缀 -> 复合切分 -> LTS -> 字母名
  if (part.empty()) return;
  if (EnLookup(part, phs)) return;
  std::vector<std::string> morph;
  if (EnMorphPhonemes(part, morph)) {
    AppendWords(phs, morph);
    return;
  }
  std::vector<std::string> sub;
  if (EnCompoundSplit(part, sub)) {
    for (const auto& p : sub) {
      if (!EnLookup(p, phs)) EnLettersPhonemes(p, phs);
    }
    return;
  }
  std::vector<std::string> lts;
  if (EnLtsPhonemes(part, lts)) {
    AppendWords(phs, lts);
    return;
  }
  EnLettersPhonemes(part, phs);
}

std::vector<std::string> SplitByChar(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t start = 0;
  for (;;) {
    size_t e = s.find(sep, start);
    out.push_back(s.substr(start, e == std::string::npos ? std::string::npos : e - start));
    if (e == std::string::npos) break;
    start = e + 1;
  }
  return out;
}

std::string RstripChar(std::string s, char c) {
  while (!s.empty() && s.back() == c) s.pop_back();
  return s;
}

std::vector<std::string> SplitCamel(const std::string& raw) {
  // 按大小写边界切分：ChatGPT -> [Chat, GPT]；HTTPServer -> [HTTP, Server]；iPhone -> [i, Phone]
  std::vector<std::string> parts;
  std::string cur(1, raw[0]);
  for (size_t i = 1; i < raw.size(); ++i) {
    const char c = raw[i];
    const bool up = std::isupper(static_cast<unsigned char>(c)) != 0;
    const bool prev_not_upper = std::isupper(static_cast<unsigned char>(raw[i - 1])) == 0;
    const bool next_lower = (i + 1 < raw.size()) && std::islower(static_cast<unsigned char>(raw[i + 1])) != 0;
    if (up && (prev_not_upper || next_lower)) {
      parts.push_back(cur);
      cur = c;
    } else {
      cur += c;
    }
  }
  parts.push_back(cur);
  return parts;
}

void LexiconFrontend::EnDottedPhonemes(const std::string& raw, std::vector<std::string>& phs) const {
  // 带句点的词：缩写展开（mr. -> mister）或首字母逐读（u.s. -> U S，Ph.D. -> P H D）
  const std::string w = LowerAscii(raw);
  const std::string core = RstripChar(w, '.');
  auto eit = kEnAbbrev.find(core);
  if (eit != kEnAbbrev.end()) {
    const std::string& exp = eit->second;
    if (kEnAbbrevSingle.count(exp) > 0) {
      EnLettersPhonemes(exp, phs);
      return;
    }
    const auto words = SplitWs(exp);
    for (size_t i = 0; i < words.size(); ++i) {
      if (i) phs.push_back(" ");
      EnWordPhonemes(words[i], false, phs);
    }
    return;
  }
  const auto segs_raw = SplitByChar(RstripChar(raw, '.'), '.');
  std::vector<std::string> segs;
  bool all_initials = !segs_raw.empty();
  for (const auto& x : segs_raw) {
    std::string xl = LowerAscii(x);
    const bool ok = IsAsciiAlphaStr(xl) &&
                    (xl.size() == 1 || (kEnInitialismParts.count(xl) > 0 && std::isupper(static_cast<unsigned char>(x[0])) != 0));
    if (!ok) all_initials = false;
    segs.push_back(std::move(xl));
  }
  if (all_initials) {
    std::string joined;
    for (const auto& x : segs) joined += x;
    EnLettersPhonemes(joined, phs);
    return;
  }
  for (size_t i = 0; i < segs.size(); ++i) {
    if (i) phs.push_back(" ");
    EnPart(segs[i], phs);
  }
}

void LexiconFrontend::EnWordPhonemes(const std::string& raw, bool spell, std::vector<std::string>& phs) const {
  // 英文词 -> 音素名（"en_..."），词与词之间用 " " 标记新的韵律词起点
  if (raw.empty()) return;
  const std::string w = LowerAscii(raw);
  if (w.find('.') != std::string::npos) {
    EnDottedPhonemes(raw, phs);
    return;
  }
  if (spell && (w == "a" || w == "am" || w == "pm")) {
    EnLettersPhonemes(w, phs);
    return;
  }
  if (w == "a" && raw == "A") {
    EnLettersPhonemes("a", phs);
    return;
  }
  const bool all_caps = IsAllUpper(raw);
  if (all_caps && w.size() <= 3 && kEnCapsCommonWords.count(w) > 0) {
    EnLettersPhonemes(w, phs);
    return;
  }
  // 全大写缩略词复数：CPUs / GPUs / APIs / LLMs / PDFs / IDs
  if (raw.size() >= 3 && raw.back() == 's') {
    const std::string stem = raw.substr(0, raw.size() - 1);
    if (IsAsciiAlphaStr(stem) && IsAllUpper(stem)) {
      std::vector<std::string> stem_phs;
      EnWordPhonemes(stem, false, stem_phs);
      if (!stem_phs.empty()) {
        EnAppendS(stem_phs, false);
        AppendWords(phs, stem_phs);
        return;
      }
    }
  }
  if (EnLookup(w, phs)) return;
  if (all_caps && w.size() <= 5) {
    EnLettersPhonemes(w, phs);
    return;
  }
  bool inner_caps = false;
  for (size_t i = 1; i < raw.size(); ++i) {
    if (std::isupper(static_cast<unsigned char>(raw[i]))) inner_caps = true;
  }
  if (inner_caps) {
    std::vector<std::string> merged;
    for (const auto& p : SplitCamel(raw)) {
      if (!merged.empty() &&
          (merged.back().size() <= 2 || !HasEnWord(LowerAscii(p))) &&
          HasEnWord(LowerAscii(merged.back() + p))) {
        merged.back() += p;
      } else {
        merged.push_back(p);
      }
    }
    for (size_t i = 0; i < merged.size(); ++i) {
      if (i) phs.push_back(" ");
      const std::string& mp = merged[i];
      const std::string mpl = LowerAscii(mp);
      if (IsAllUpper(mp) && mp.size() <= 5 && !HasEnWord(mpl)) {
        EnLettersPhonemes(mp, phs);
      } else if (IsAllUpper(mp) && mp.size() <= 3 && kEnCapsCommonWords.count(mpl) > 0) {
        EnLettersPhonemes(mp, phs);
      } else {
        EnPart(mpl, phs);
      }
    }
    return;
  }
  std::vector<std::string> morph;
  if (EnMorphPhonemes(w, morph)) {
    AppendWords(phs, morph);
    return;
  }
  std::vector<std::string> parts;
  if (EnCompoundSplit(w, parts)) {
    for (size_t i = 0; i < parts.size(); ++i) {
      if (i) phs.push_back(" ");
      EnPart(parts[i], phs);
    }
    return;
  }
  std::vector<std::string> lts;
  if (EnLtsPhonemes(w, lts)) {
    AppendWords(phs, lts);
    return;
  }
  EnLettersPhonemes(w, phs);
}

std::vector<PhonemeToken> LexiconFrontend::EnWordToTokens(const std::string& word, int64_t first_bound,
                                                          bool final, bool trailing_period,
                                                          bool spell) const {
  (void)final;
  std::vector<std::string> phs;
  EnWordPhonemes(word, spell, phs);
  std::vector<PhonemeToken> toks;
  int64_t b = first_bound;
  for (const auto& ph : phs) {
    if (ph == " ") {
      b = 2;
      continue;
    }
    toks.push_back({TokenId(ph), 2, b});
    b = 0;
  }
  if (trailing_period) {
    const int64_t pid = TokenId(".");
    if (pid != unk_id_) toks.push_back({pid, 0, 0});
  }
  return toks;
}

// ------------------------------------------------------------------
// 数字 / TN
// ------------------------------------------------------------------
std::vector<PhonemeToken> LexiconFrontend::NumberTokens(const std::string& raw, bool is_zh, bool final,
                                                       const std::string& next_letter,
                                                       const std::string& zh_unit, bool no_liang,
                                                       int64_t first_bound) const {
  std::vector<PhonemeToken> toks;
  int64_t b = first_bound;
  for (const auto& ns : NormalizeNumber(raw, is_zh, final, next_letter, zh_unit, no_liang)) {
    if (ns.kind == 0) {
      for (const auto& u : ZhSpanToUnits(DecodeUtf8(ns.text), b)) {
        toks.insert(toks.end(), u.tokens.begin(), u.tokens.end());
      }
    } else if (ns.kind == 1) {
      for (size_t i = 0; i < ns.words.size(); ++i) {
        const auto wt = EnWordToTokens(ns.words[i], i == 0 ? b : 2, false, false, ns.words[i] == "a");
        toks.insert(toks.end(), wt.begin(), wt.end());
      }
    } else {
      const int64_t pid = TokenId(std::string(1, ns.punct));
      if (pid != unk_id_) toks.push_back({pid, 0, 0});
      b = 4;
      continue;
    }
    b = 2;
  }
  return toks;
}

std::string LexiconFrontend::NormalizeNumberText(const std::string& raw, bool is_zh, bool final,
                                                 const std::string& zh_unit) const {
  std::string out;
  for (const auto& ns : NormalizeNumber(raw, is_zh, final, "", zh_unit, false)) {
    if (!out.empty()) out += " ";
    if (ns.kind == 0) {
      out += ns.text;
    } else if (ns.kind == 1) {
      out += JoinWords(ns.words);
    } else {
      out += ns.punct;
    }
  }
  return out;
}

std::string LexiconFrontend::NormalizeZhNumber(const std::string& num_str, bool is_percent) const {
  return NormalizeNumberText((is_percent ? "%" : "") + num_str, true);
}

std::string LexiconFrontend::NormalizeEnNumber(const std::string& num_str, bool is_percent) const {
  return NormalizeNumberText((is_percent ? "%" : "") + num_str, false);
}

std::vector<PhonemeToken> LexiconFrontend::TextToTokens(const std::string& utf8_text) const {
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
  num_prefix_.clear();
  active_mode_ = ActiveMode::kNone;
  zh_first_bound_ = 4;
  zh_chars_.clear();
  zh_units_.clear();
  en_first_bound_ = 4;
  en_word_.clear();
  en_ph_start_ = 0;
  en_emitted_.clear();
  en_spell_ = false;
  en_dot_space_ = false;
  en_cap_a_space_ = false;
  en_clause_words_ = 0;
  num_first_bound_ = 4;
  num_is_zh_ = true;
  num_no_liang_ = false;
  num_raw_.clear();
  num_tail_.clear();
  num_ph_start_ = 0;
  num_emitted_.clear();
  prev_was_number_ = false;
  speculative_emits_ = 0;
  patches_emitted_ = 0;
  patches_clipped_ = 0;
}

void SpeculativeStreamingFrontend::EnsureBos(std::vector<PhonemeUpdate>& updates) {
  if (!bos_emitted_) {
    bos_emitted_ = true;
    EmitRawAppend({{fe_.bos_id(), 0, 0}}, updates);
  }
}

void SpeculativeStreamingFrontend::EmitRawAppend(const std::vector<PhonemeToken>& toks,
                                                 std::vector<PhonemeUpdate>& updates) {
  if (toks.empty()) return;
  if (!updates.empty() && !updates.back().is_patch) {
    updates.back().tokens.insert(updates.back().tokens.end(), toks.begin(), toks.end());
  } else {
    PhonemeUpdate up;
    up.is_patch = false;
    up.from_global_idx = total_emitted_;
    up.tokens = toks;
    updates.push_back(std::move(up));
  }
  total_emitted_ += static_cast<int64_t>(toks.size());
}

void SpeculativeStreamingFrontend::EmitTailReconcile(int64_t base_global_idx,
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

void SpeculativeStreamingFrontend::ReconcileZh(int64_t committed_count,
                                               std::vector<PhonemeUpdate>& updates) {
  if (zh_chars_.empty()) return;

  // Atomic Syllable Commit Barrier:
  // Any previously emitted unit with ph_start < committed_count is FROZEN
  // (already committed or straddling commit boundary -> must NEVER be altered).
  size_t freeze_units = 0;
  while (freeze_units < zh_units_.size() && zh_units_[freeze_units].ph_start < committed_count) {
    ++freeze_units;
  }

  const size_t freeze_char_idx = (freeze_units > 0) ? zh_units_[freeze_units - 1].char_end : 0;
  const int64_t freeze_ph_start =
      (freeze_units > 0) ? zh_units_[freeze_units - 1].ph_end
                         : (zh_units_.empty() ? total_emitted_ : zh_units_[0].ph_start);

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
    old_tail.insert(old_tail.end(), zh_units_[i].tokens.begin(), zh_units_[i].tokens.end());
  }

  // Build new mutable units starting at freeze_char_idx
  std::vector<EmittedUnit> new_units;
  new_units.reserve(full_units.size());
  for (size_t i = 0; i < freeze_units; ++i) {
    new_units.push_back(zh_units_[i]);
  }

  std::vector<PhonemeToken> new_tail;
  int64_t cursor = freeze_ph_start;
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
      }
      continue;
    }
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

  EmitTailReconcile(freeze_ph_start, old_tail, new_tail, updates);
  zh_units_ = std::move(new_units);
}

bool SpeculativeStreamingFrontend::ReconcileEn(int64_t committed_count,
                                               std::vector<PhonemeUpdate>& updates, bool final,
                                               bool next_is_break, const std::string& next_char) {
  if (en_word_.empty()) return false;
  std::string word = en_word_;
  bool dotted = !word.empty() && word.back() == '.';
  const std::string core = RstripChar(LowerAscii(word), '.');
  bool plain_word = false;
  const bool next_is_digit = next_char.size() == 1 && IsDigitByte(next_char[0]);
  const bool next_upper = next_char.size() == 1 && std::isupper(static_cast<unsigned char>(next_char[0])) != 0;
  const bool next_lower = next_char.size() == 1 && std::islower(static_cast<unsigned char>(next_char[0])) != 0;
  if (final && dotted && kEnAbbrevNeedsNumber.count(core) > 0 && !next_is_digit) {
    word = RstripChar(word, '.');  // "no." 后面不是数字：按普通词处理，句点单独输出
    plain_word = true;
  } else if (final && dotted && core == "st" && next_upper) {
    word = "saint";  // "St. Louis" -> saint；"Main St." -> street
    dotted = false;
  } else if (final && word == "A" && en_cap_a_space_ && next_lower) {
    word = "a";  // 句首 "A cat..." 读冠词 AH0；"Plan A" / "A B C" 读字母 EY1
  }
  // 首字母缩写（J. K. Rowling）后面直接跟大写词时，句点属于缩写而非句末
  const bool initial_like = dotted && !plain_word && core.size() == 1 && next_upper;
  const bool trailing = final && next_is_break && dotted &&
                        (plain_word || (kEnAbbrev.count(core) == 0 && !initial_like));
  const bool promoted_phrase = (en_first_bound_ == 2 && en_clause_words_ >= 4 && kEnPhraseBreakWords.count(core) > 0);
  const int64_t eff_bound = promoted_phrase ? 3 : en_first_bound_;
  auto new_toks = fe_.EnWordToTokens(word, eff_bound, final, trailing, en_spell_);
  if (en_emitted_.empty()) {
    en_ph_start_ = total_emitted_;
    EmitRawAppend(new_toks, updates);
    en_emitted_ = std::move(new_toks);
    speculative_emits_ += 1;
    return promoted_phrase;
  }
  if (en_ph_start_ < committed_count) {
    // Word already began committing; don't corrupt mid-word phonemes
    if (new_toks != en_emitted_) patches_clipped_ += 1;
    return promoted_phrase;
  }
  EmitTailReconcile(en_ph_start_, en_emitted_, new_toks, updates);
  en_emitted_ = std::move(new_toks);
  return promoted_phrase;
}

bool SpeculativeStreamingFrontend::EnCanTakeDot() const {
  // 当前英文词能否把紧随的 '.' 并入（缩写 mr./st./ms. 或首字母缩写 u.s./J./Ph.D.）
  const std::string w = LowerAscii(en_word_);
  if (w.empty()) return false;
  if (w.find('.') == std::string::npos) {
    if (w.size() == 1 && IsAsciiAlphaStr(w)) return true;
    if (kEnInitialismParts.count(w) > 0 && std::isupper(static_cast<unsigned char>(en_word_[0])) != 0) {
      return true;
    }
    return kEnAbbrev.count(w) > 0 && kEnAbbrevDotted.count(w) == 0;
  }
  if (w.back() == '.') return false;
  const std::string last = SplitByChar(w, '.').back();
  const std::string raw_last = SplitByChar(en_word_, '.').back();
  return (last.size() == 1 && IsAsciiAlphaStr(last)) || kEnAbbrev.count(last) > 0 ||
         (kEnInitialismParts.count(last) > 0 && !raw_last.empty() &&
          std::isupper(static_cast<unsigned char>(raw_last[0])) != 0);
}

std::string SpeculativeStreamingFrontend::NumUnit() const {
  return (num_is_zh_ && kZhNumUnitSet.count(num_tail_) > 0) ? num_tail_ : std::string();
}

std::string SpeculativeStreamingFrontend::NumDigitBody() const {
  std::string out;
  for (char c : num_raw_) {
    if (IsDigitByte(c)) out += c;
  }
  return out;
}

bool SpeculativeStreamingFrontend::NumBodyOpen() const {
  // 数字主体末尾是否为数字（可接 % / 温度 / 字母后缀 / 分隔符）
  return !num_raw_.empty() && IsDigitByte(num_raw_.back());
}

bool SpeculativeStreamingFrontend::NumCanExtend() const {
  // 是否还能接数字（末尾是数字，或 "3." / "12:" 这样悬挂着的分隔符）
  return !num_raw_.empty() && (IsDigitByte(num_raw_.back()) || kEnNumSeparators.find(num_raw_.back()) != std::string::npos);
}

std::pair<bool, bool> SpeculativeStreamingFrontend::NumSuffixOk(const std::string& cand) const {
  const std::string& raw = num_raw_;
  if (!raw.empty() && EndsWith(raw, "°")) {
    return {cand == "c" || cand == "f", cand == "c" || cand == "f"};
  }
  if (raw.empty() || !IsDigitByte(raw.back())) return {false, false};
  if (cand == "n" || cand == "nd" || cand == "r" || cand == "rd" || cand == "t" || cand == "th") {
    return {true, cand == "nd" || cand == "rd" || cand == "th"};
  }
  if (cand == "s" || cand == "st") {
    return {true, cand == "st"};  // "s" 可能是 "st" 的前缀，留到定稿再按年代处理
  }
  if (!num_is_zh_ && (cand == "a" || cand == "am" || cand == "p" || cand == "pm")) {
    const std::string digits = NumDigitBody();
    const bool ok = raw.find(':') != std::string::npos ||
                    (raw == digits && digits.size() <= 2 && ToInt(digits) <= 12);
    return {ok, ok && (cand == "am" || cand == "pm")};
  }
  return {false, false};
}

void SpeculativeStreamingFrontend::ReconcileNumber(int64_t committed_count,
                                                   std::vector<PhonemeUpdate>& updates, bool final,
                                                   const std::string& next_letter,
                                                   const std::string& unit) {
  // 数字在结束前不发射：推测读法一旦被提交就无法再修正（手机号 / 日期等）
  if (num_raw_.empty() || !final) return;
  auto new_toks = fe_.NumberTokens(num_raw_, num_is_zh_, final, next_letter, unit, num_no_liang_,
                                   num_first_bound_);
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

bool SpeculativeStreamingFrontend::NumCanMergeDecadeS() const {
  const std::string digits = NumDigitBody();
  return LowerAscii(num_tail_) == "s" && !num_is_zh_ && !num_raw_.empty() &&
         IsDigitByte(num_raw_.back()) && (digits.size() == 2 || digits.size() == 4);
}

void SpeculativeStreamingFrontend::NumFinalize(int64_t committed_count,
                                               std::vector<PhonemeUpdate>& updates,
                                               const std::string& next_letter) {
  const std::string unit = NumUnit();
  if (NumCanMergeDecadeS() && next_letter.empty()) {
    num_raw_ += "s";  // 90s / 1990s：年代后缀在数字结束时并入
    num_tail_.clear();
  }
  if (!num_raw_.empty()) {
    ReconcileNumber(committed_count, updates, true, next_letter, unit);
  }
  num_raw_.clear();
  num_tail_.clear();
  num_emitted_.clear();
  pending_bound_ = 2;
  active_mode_ = ActiveMode::kNone;
  prev_was_number_ = true;
}

namespace {
// 把试探失败的尾部（保持原样）与当前字符塞回 work 开头重新处理
void PushBackTail(std::vector<char32_t>& work, const std::string& tail, char32_t ch) {
  auto cps = LexiconFrontend::DecodeUtf8(tail);
  std::vector<char32_t> pb(cps.begin(), cps.end());
  pb.push_back(ch);
  work.insert(work.begin(), pb.begin(), pb.end());
}
}  // namespace

void SpeculativeStreamingFrontend::NumFeed(char32_t ch, int64_t committed_count,
                                           std::vector<PhonemeUpdate>& updates,
                                           std::vector<char32_t>& work) {
  // 数字模式下处理一个字符；需要结束数字时把当前字符（及试探失败的尾部）塞回 work 重新处理
  if (IsAsciiDigitCp(ch)) {
    if (!num_tail_.empty() || !NumCanExtend()) {
      const std::string tail = num_tail_;
      num_tail_.clear();
      NumFinalize(committed_count, updates, "");
      PushBackTail(work, tail, ch);
      return;
    }
    num_raw_ += static_cast<char>(ch);
    return;
  }
  if (IsNumSep(ch)) {
    if (NumCanMergeDecadeS()) {
      NumFinalize(committed_count, updates, "");
      work.insert(work.begin(), ch);
      return;
    }
    if (!num_tail_.empty() || !NumBodyOpen()) {
      const std::string tail = num_tail_;
      num_tail_.clear();
      NumFinalize(committed_count, updates, "");
      PushBackTail(work, tail, ch);
      return;
    }
    num_raw_ += static_cast<char>(ch);
    return;
  }
  if (ch == U'%') {
    if (!num_tail_.empty() || !NumBodyOpen()) {
      const std::string tail = num_tail_;
      num_tail_.clear();
      NumFinalize(committed_count, updates, "");
      PushBackTail(work, tail, ch);
      return;
    }
    num_raw_ += "%";
    NumFinalize(committed_count, updates, "");
    return;
  }
  if (ch == U'°' || ch == U'℃' || ch == U'℉') {
    if (!num_tail_.empty() || !NumBodyOpen()) {
      const std::string tail = num_tail_;
      num_tail_.clear();
      NumFinalize(committed_count, updates, "");
      PushBackTail(work, tail, ch);
      return;
    }
    num_raw_ += (ch == U'℃') ? std::string("°c") : (ch == U'℉') ? std::string("°f") : std::string("°");
    if (ch != U'°') NumFinalize(committed_count, updates, "");
    return;
  }
  if (IsAsciiAlpha(ch)) {
    const std::string tail_lc = LowerAscii(num_tail_) + static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    const auto ok = NumSuffixOk(tail_lc);
    if (ok.first) {
      num_tail_ += static_cast<char>(ch);
      if (ok.second) {
        num_raw_ += LowerAscii(num_tail_);
        num_tail_.clear();
      }
      return;
    }
    const std::string tail = num_tail_;
    num_tail_.clear();
    const std::string next_letter(1, static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    NumFinalize(committed_count, updates, next_letter);
    PushBackTail(work, tail, ch);
    return;
  }
  if (LexiconFrontend::IsCjk(ch) && num_is_zh_) {
    const std::string cand = num_tail_ + LexiconFrontend::EncodeUtf8Char(ch);
    if (kZhUnitPrefixes.count(cand) > 0) {
      num_tail_ = cand;
      return;
    }
    const std::string tail = num_tail_;
    num_tail_.clear();
    NumFinalize(committed_count, updates, "");
    if (kZhNumUnitSet.count(tail) == 0) PushBackTail(work, tail, ch);
    else work.insert(work.begin(), ch);
    return;
  }
  if (NumCanMergeDecadeS()) {
    NumFinalize(committed_count, updates, "");
    work.insert(work.begin(), ch);
    return;
  }
  // 其它（空格 / 标点 / 符号）
  const std::string tail = num_tail_;
  num_tail_.clear();
  NumFinalize(committed_count, updates, "");
  PushBackTail(work, tail, ch);
}

void SpeculativeStreamingFrontend::FinalizeActive(int64_t committed_count,
                                                  std::vector<PhonemeUpdate>& updates,
                                                  bool next_is_break, char32_t next_char) {
  if (active_mode_ == ActiveMode::kZh) {
    zh_chars_.clear();
    zh_units_.clear();
    pending_bound_ = 2;
    en_clause_words_ = 0;
  } else if (active_mode_ == ActiveMode::kEn) {
    const bool promoted = ReconcileEn(committed_count, updates, true, next_is_break,
                                      next_char ? LexiconFrontend::EncodeUtf8Char(next_char) : std::string());
    en_clause_words_ = promoted ? 1 : (en_clause_words_ + 1);
    en_word_.clear();
    en_emitted_.clear();
    en_dot_space_ = false;
    en_cap_a_space_ = false;
    pending_bound_ = 2;
  } else if (active_mode_ == ActiveMode::kNumber) {
    NumFinalize(committed_count, updates, "");
  }
  active_mode_ = ActiveMode::kNone;
}

void SpeculativeStreamingFrontend::StartEn(char32_t ch, int64_t committed_count,
                                           std::vector<PhonemeUpdate>& updates) {
  FinalizeActive(committed_count, updates, ch == U'\'' || ch == U'.' || ch == U'-', 0);
  active_mode_ = ActiveMode::kEn;
  en_first_bound_ = pending_bound_;
  en_word_.clear();
  en_emitted_.clear();
  en_dot_space_ = false;
  en_cap_a_space_ = false;
  en_spell_ = prev_was_number_;  // 紧跟数字的 am / pm 按字母读
}

namespace {
bool IsNumPrefixChar(char32_t cp) {
  return cp == U'-' || cp == U'+' || cp == U'±' || cp == U'￥' || cp == U'¥' || cp == U'$' || cp == U'€' || cp == U'£';
}
bool IsPuncChar(char32_t cp) {
  return cp == U',' || cp == U'.' || cp == U'?' || cp == U'!' || cp == U';' || cp == U':';
}
}  // namespace

void SpeculativeStreamingFrontend::ProcessChar(char32_t ch, char32_t nxt, int64_t committed_count,
                                               std::vector<PhonemeUpdate>& updates,
                                               std::vector<char32_t>& work) {
  if (!num_prefix_.empty() && !IsAsciiDigitCp(ch) && !IsNumPrefixChar(ch)) {
    num_prefix_.clear();  // 挂起的符号后面不是数字：丢弃
  }

  // Handle Bznsyp prosody markers '#1'..'#4'
  if (pending_hash_) {
    pending_hash_ = false;
    if (ch >= U'1' && ch <= U'4') {
      FinalizeActive(committed_count, updates, false, 0);
      if (ch != U'4') {
        const int64_t b = 2 + static_cast<int64_t>(ch - U'1');
        pending_bound_ = std::max(pending_bound_, b);
      }
      return;
    }
  }
  if (ch == U'#') {
    pending_hash_ = true;
    return;
  }

  if (active_mode_ == ActiveMode::kNumber) {
    NumFeed(ch, committed_count, updates, work);
    return;
  }

  // 1. Chinese CJK character: ZERO holdback! Append & reconcile immediately.
  if (LexiconFrontend::IsCjk(ch)) {
    seen_zh_ = true;
    if (active_mode_ != ActiveMode::kNone && active_mode_ != ActiveMode::kZh) {
      FinalizeActive(committed_count, updates, false, 0);
    }
    if (active_mode_ != ActiveMode::kZh) {
      active_mode_ = ActiveMode::kZh;
      zh_first_bound_ = pending_bound_;
      zh_chars_.clear();
      zh_units_.clear();
    }
    zh_chars_.push_back(ch);
    prev_was_number_ = false;
    // Coalesce consecutive CJK chars within the same PushText call before reconciling,
    // while still emitting immediately if chunk has 1 char or ends here!
    const bool next_is_cjk = nxt != 0 && LexiconFrontend::IsCjk(nxt);
    if (!next_is_cjk) {
      ReconcileZh(committed_count, updates);
    }
    return;
  }

  // 2. Digit: start a numeric expression (held until its end is known)
  if (IsAsciiDigitCp(ch)) {
    const char32_t prev_cjk = (active_mode_ == ActiveMode::kZh && !zh_chars_.empty()) ? zh_chars_.back() : 0;
    FinalizeActive(committed_count, updates, false, ch);
    active_mode_ = ActiveMode::kNumber;
    num_first_bound_ = pending_bound_;
    if (default_lang_ == "zh") {
      num_is_zh_ = true;
    } else if (default_lang_ == "en") {
      num_is_zh_ = false;
    } else {
      num_is_zh_ = seen_zh_ || !seen_en_;
    }
    num_no_liang_ = prev_cjk == U'第' || prev_cjk == U'初';
    num_raw_ = num_prefix_ + static_cast<char>(ch);
    num_prefix_.clear();
    num_tail_.clear();
    num_emitted_.clear();
    return;
  }

  // 3. Sign / currency prefix symbols: hold until we know whether a digit follows
  if (IsNumPrefixChar(ch) && !(active_mode_ == ActiveMode::kEn && ch == U'-')) {
    FinalizeActive(committed_count, updates, false, 0);
    if (LexiconFrontend::DecodeUtf8(num_prefix_).size() < 2) {
      num_prefix_ += LexiconFrontend::EncodeUtf8Char(ch);
    }
    return;
  }

  // 4. English letters (and internal ' - .)
  if (IsAsciiAlpha(ch) ||
      (active_mode_ == ActiveMode::kEn && (ch == U'\'' || ch == U'-')) ||
      (active_mode_ == ActiveMode::kEn && ch == U'.' && EnCanTakeDot())) {
    seen_en_ = true;
    if (active_mode_ != ActiveMode::kEn) {
      StartEn(ch, committed_count, updates);
    } else if (en_cap_a_space_) {
      FinalizeActive(committed_count, updates, true, ch);
      StartEn(ch, committed_count, updates);
    } else if (en_dot_space_ || (!en_word_.empty() && en_word_.back() == '.')) {
      // 已完成的缩写（mr.）或跨过空格的首字母缩写（J. K.）后跟字母：结束缩写，另起一个词
      const std::string core = RstripChar(LowerAscii(en_word_), '.');
      const size_t dot_pos = core.rfind('.');
      const bool is_multi_dot_initial = !en_dot_space_ && dot_pos != std::string::npos &&
                                        (core.size() - dot_pos - 1) == 1;
      if (en_dot_space_ || (kEnAbbrev.count(core) > 0 && !is_multi_dot_initial)) {
        FinalizeActive(committed_count, updates, en_dot_space_, ch);
        StartEn(ch, committed_count, updates);
      }
    }
    en_word_ += static_cast<char>(ch);
    prev_was_number_ = false;
    // 只有已经看到词的结束符才发射；分块边界（nxt 为空）以及待上下文消歧的带点缩写 / 句首 "A" 不提前推测
    const bool word_cont = IsAsciiAlpha(nxt) || nxt == U'\'' || nxt == U'-' ||
                           (nxt == U'.' && EnCanTakeDot());
    const bool defer_ctx = (!en_word_.empty() && en_word_.back() == '.') ||
                           (en_word_ == "A" && en_first_bound_ == 4);
    if (nxt != 0 && !word_cont && !defer_ctx) {
      ReconcileEn(committed_count, updates, false, false, "");
    }
    return;
  }

  // 5. Punctuation
  if (IsPuncChar(ch)) {
    FinalizeActive(committed_count, updates, true, ch);
    const int64_t pid = fe_.TokenId(std::string(1, static_cast<char>(ch)));
    if (pid != fe_.unk_id()) {
      EmitRawAppend({{pid, 0, 0}}, updates);
    }
    pending_bound_ = 4;
    en_clause_words_ = 0;
    prev_was_number_ = false;
    return;
  }

  // 6. Whitespace / other separators
  if (active_mode_ == ActiveMode::kEn) {
    if (ch == U' ' && en_word_.find('.') != std::string::npos) {
      en_dot_space_ = true;  // "no. 5" / "J. K. Rowling" / "St. Louis"：等下一个非空格字符再定稿
      return;
    }
    if (ch == U' ' && en_word_ == "A" && en_first_bound_ == 4) {
      en_cap_a_space_ = true;  // 句首 "A"：等下一个非空格字符区分 "A cat" 与 "A B C"
      return;
    }
    // 只用当前字符做判断（不能用 nxt），保证逐字 / 整句结果一致
    FinalizeActive(committed_count, updates, true, ch);
  } else if (active_mode_ == ActiveMode::kZh && !zh_chars_.empty()) {
    ReconcileZh(committed_count, updates);
  }
}

std::vector<PhonemeUpdate> SpeculativeStreamingFrontend::PushText(const std::string& utf8_chunk,
                                                                  int64_t committed_count) {
  std::vector<PhonemeUpdate> updates;
  if (finished_ || utf8_chunk.empty()) return updates;

  auto cps = DecodeUtf8Streaming(utf8_chunk, utf8_carry_);
  if (cps.empty()) return updates;
  EnsureBos(updates);

  const size_t n = cps.size();
  for (size_t i = 0; i < n; ++i) {
    std::vector<char32_t> work{cps[i]};
    while (!work.empty()) {
      const char32_t raw_cp = work.front();
      work.erase(work.begin());
      const char32_t ch = LexiconFrontend::NormalizeChar(raw_cp);
      const char32_t nxt_raw = !work.empty() ? work.front() : (i + 1 < n ? cps[i + 1] : 0);
      const char32_t nxt = nxt_raw ? LexiconFrontend::NormalizeChar(nxt_raw) : 0;
      ProcessChar(ch, nxt, committed_count, updates, work);
    }
  }
  return updates;
}

std::vector<PhonemeUpdate> SpeculativeStreamingFrontend::Finish(int64_t committed_count) {
  std::vector<PhonemeUpdate> updates;
  if (finished_) return updates;
  EnsureBos(updates);
  num_prefix_.clear();
  if (active_mode_ == ActiveMode::kZh && !zh_chars_.empty()) {
    ReconcileZh(committed_count, updates);
  } else if (active_mode_ == ActiveMode::kEn) {
    ReconcileEn(committed_count, updates, true, true, "");
  } else if (active_mode_ == ActiveMode::kNumber) {
    NumFinalize(committed_count, updates, "");
  }
  FinalizeActive(committed_count, updates, true, 0);
  EmitRawAppend({{fe_.eos_id(), 0, 0}}, updates);
  finished_ = true;
  return updates;
}

}  // namespace aethertts
