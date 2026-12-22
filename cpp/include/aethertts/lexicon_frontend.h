#ifndef AETHERTTS_LEXICON_FRONTEND_H_
#define AETHERTTS_LEXICON_FRONTEND_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace aethertts {

struct PhonemeToken {
  int64_t phoneme_id = 0;
  int64_t lang_id = 0;
  int64_t boundary_id = 0;

  bool operator==(const PhonemeToken& o) const {
    return phoneme_id == o.phoneme_id && lang_id == o.lang_id &&
           boundary_id == o.boundary_id;
  }
  bool operator!=(const PhonemeToken& o) const { return !(*this == o); }
};

struct PhonemeUpdate {
  bool is_patch = false;
  int64_t from_global_idx = 0;  // Used when is_patch == true
  std::vector<PhonemeToken> tokens;
};

// 数字表达式的朗读片段（与 scripts/lexicon_frontend.py normalize_number 一致）
struct NumSegment {
  int kind = 0;  // 0: zh 文本, 1: en 词列表, 2: 标点
  std::string text;
  std::vector<std::string> words;
  char punct = 0;
};

// 数字表达式 -> 朗读片段。raw 可含正负 / 货币前缀、数字段与 . , : / - ~ 分隔符、
// 以及已并入的后缀（% / °c / °f / ° / st|nd|rd|th / am|pm / s）。
std::vector<NumSegment> NormalizeNumber(const std::string& raw, bool is_zh,
                                        bool final, const std::string& next_letter,
                                        const std::string& zh_unit, bool no_liang);
std::string ZhCardinal(uint64_t n, bool liang);
std::string EnCardinal(uint64_t n);
std::string EnOrdinal(uint64_t n);
std::string EnYear(int n);
std::string EnDecade(int n);

// Zero-dependency static lexicon + DAG word segmenter + bilingual phoneme G2P.
// Replaces Python jieba + pypinyin + g2p_en with offline-compiled TSV lexicons.
class LexiconFrontend {
 public:
  LexiconFrontend() = default;

  // Initialize vocab from onnx_meta.json and load TSV lexicons from lexicon_dir.
  void Load(const std::vector<std::string>& vocab,
            const std::string& lexicon_dir,
            const std::string& default_lang = "bilingual");

  // Full offline text -> (phoneme_ids, lang_ids, boundary_ids) with <bos>..<eos>.
  std::vector<PhonemeToken> TextToTokens(const std::string& utf8_text) const;

  // Segment a pure CJK codepoint span using jieba-equivalent DAG DP.
  std::vector<std::pair<size_t, size_t>> SegmentZh(
      const std::vector<char32_t>& chars) const;

  // Convert a pure CJK codepoint span into per-syllable units with sandhi/erhua/bounds.
  struct SyllableUnit {
    size_t char_start = 0;
    size_t char_end = 0;  // Usually char_start + 1; char_start + 2 when merged with '儿'
    std::vector<PhonemeToken> tokens;
  };

  std::vector<SyllableUnit> ZhSpanToUnits(const std::vector<char32_t>& chars,
                                          int64_t first_bound) const;

  // Convert an English word (ASCII letters / ' / - / .) into tokens.
  // trailing_period: emit a "." token after the word (dotted abbreviation that
  // turned out to end a sentence); spell: force letter names for "am"/"pm".
  std::vector<PhonemeToken> EnWordToTokens(const std::string& word,
                                           int64_t first_bound, bool final = false,
                                           bool trailing_period = false,
                                           bool spell = false) const;

  // English word -> phoneme names ("en_..."), with "" marking a new prosodic word.
  void EnWordPhonemes(const std::string& raw, bool spell,
                      std::vector<std::string>& phs) const;

  // Number expression -> tokens (shared by offline and speculative streaming paths).
  std::vector<PhonemeToken> NumberTokens(const std::string& raw, bool is_zh,
                                         bool final, const std::string& next_letter,
                                         const std::string& zh_unit, bool no_liang,
                                         int64_t first_bound) const;

  // Debug / test helper: spoken text of a number expression.
  std::string NormalizeNumberText(const std::string& raw, bool is_zh,
                                  bool final = true,
                                  const std::string& zh_unit = "") const;
  std::string NormalizeZhNumber(const std::string& num_str, bool is_percent) const;
  std::string NormalizeEnNumber(const std::string& num_str, bool is_percent) const;

  int64_t TokenId(const std::string& tok) const;
  int64_t pad_id() const { return pad_id_; }
  int64_t bos_id() const { return bos_id_; }
  int64_t eos_id() const { return eos_id_; }
  int64_t unk_id() const { return unk_id_; }
  const std::string& default_lang() const { return default_lang_; }
  bool HasZhLexicon() const { return has_zh_; }

  // Helper utilities exposed for streaming frontend
  static std::vector<char32_t> DecodeUtf8(const std::string& s);
  static std::string EncodeUtf8(const std::vector<char32_t>& cps);
  static std::string EncodeUtf8Char(char32_t cp);
  static bool IsCjk(char32_t cp);
  static char32_t NormalizeChar(char32_t cp);

 private:
  // Flat lexicon storage. The TSVs hold ~127k English and ~90k Chinese entries; as node-based
  // containers (unordered_map<string, vector<string>> etc.) that is ~45 MB + ~23 MB resident,
  // as sorted indexes over one key blob per language with interned ids only a few MB.
  struct ZhChar {
    char32_t cp;
    int32_t freq;
    uint32_t py_id;  // index into syl_pool_
  };
  struct ZhWord {
    uint32_t key_off;
    uint32_t ovr_off;  // index into zh_ovr_
    int32_t freq;
    uint16_t key_len;
    uint16_t n_ovr;
  };
  struct EnWord {
    uint32_t key_off;
    uint32_t ids_off;  // index into en_ids_
    uint16_t key_len;
    uint16_t n_ids;
  };
  struct KeyRef {  // bytes of one key inside a key blob
    uint32_t off;
    uint16_t len;
  };

  void SplitZhSyllable(const std::string& syl, std::vector<std::string>& out) const;
  bool IsLexicalNonErhua(const std::vector<char32_t>& chars, size_t idx) const;

  // Lexicon lookups: binary search over the sorted indexes.
  const ZhChar* FindZhChar(char32_t cp) const;
  const ZhWord* FindZhWord(std::string_view w) const;
  bool HasZhPrefix(std::string_view w) const;
  bool EnWordsGet(std::string_view w, std::vector<std::string>& phonemes) const;  // replaces on hit
  bool EnWordsAppend(std::string_view w, std::vector<std::string>& phonemes) const;
  bool HasEnWord(std::string_view w) const;

  // English helpers (mirror scripts/lexicon_frontend.py)
  void EnPush(std::vector<std::string>& phs, const std::string& arpabets) const;
  void EnLettersPhonemes(const std::string& s, std::vector<std::string>& phs) const;
  void EnAppendS(std::vector<std::string>& phs, bool stressed_hiz = false) const;
  void EnAppendEd(std::vector<std::string>& phs) const;
  bool EnLookup(const std::string& w, std::vector<std::string>& phs) const;
  bool EnSuffixPhonemes(const std::string& w, std::vector<std::string>& out) const;
  bool EnMorphPhonemes(const std::string& w, std::vector<std::string>& out) const;
  bool EnLtsPhonemes(const std::string& w, std::vector<std::string>& out) const;
  void EnPart(const std::string& part, std::vector<std::string>& phs) const;
  bool EnCompoundSplit(const std::string& w, std::vector<std::string>& out) const;
  void EnDottedPhonemes(const std::string& raw, std::vector<std::string>& phs) const;

  std::unordered_map<std::string, int64_t> tok2id_;
  std::vector<std::string> vocab_;  // vocab_[id] is the token string (expands en_ids_)
  int64_t pad_id_ = 0;
  int64_t bos_id_ = 1;
  int64_t eos_id_ = 2;
  int64_t unk_id_ = 3;
  std::string default_lang_ = "bilingual";
  bool has_zh_ = false;

  // Chinese lexicon
  std::vector<ZhChar> zh_chars_;      // sorted by cp
  std::vector<std::string> syl_pool_;  // interned pinyin syllables ("ni3", ...)
  std::string zh_keys_;               // UTF-8 word keys, back to back
  std::vector<ZhWord> zh_words_;      // sorted by key
  std::vector<uint32_t> zh_ovr_;      // override pinyin ids into syl_pool_
  std::vector<KeyRef> zh_prefixes_;   // every UTF-8 prefix of a zh word, sorted + deduplicated
  size_t max_word_len_ = 8;
  double log_total_freq_ = 1.0;

  // English lexicon: lowercase key -> "en_XX" phoneme vocab ids
  std::string en_keys_;
  std::vector<EnWord> en_words_;  // sorted by key
  std::vector<uint16_t> en_ids_;
};

// Zero-delay speculative streaming frontend with uncommitted lookahead patching.
// Never queues CJK characters: emits phonemes immediately on every character,
// and emits Patch updates whenever later context alters uncommitted phonemes
// (polyphones, 一/不 sandhi, 3rd-tone sandhi, erhua, word boundaries).
// English words and numeric expressions are emitted only once their end is
// known (no provisional emission that could be committed before a fix-up).
// Already-committed syllables (ph_start < committed_count) are strictly frozen.
class SpeculativeStreamingFrontend {
 public:
  explicit SpeculativeStreamingFrontend(const LexiconFrontend& frontend,
                                        const std::string& default_lang = "");

  void SetDefaultLanguage(const std::string& lang) { default_lang_ = lang.empty() ? "bilingual" : lang; }
  void Reset();

  // Feed arbitrary UTF-8 text chunk (even 1 byte / 1 char at a time).
  // `committed_count` is the current number of committed phonemes in the downstream
  // acoustic engine. Returns append/patch operations to apply downstream.
  std::vector<PhonemeUpdate> PushText(const std::string& utf8_chunk,
                                      int64_t committed_count);

  // Flush any remaining state and emit <eos>.
  std::vector<PhonemeUpdate> Finish(int64_t committed_count);

  int64_t total_emitted() const { return total_emitted_; }
  int64_t speculative_emits() const { return speculative_emits_; }
  int64_t patches_emitted() const { return patches_emitted_; }
  int64_t patches_clipped() const { return patches_clipped_; }

 private:
  enum class ActiveMode { kNone, kZh, kEn, kNumber };

  struct EmittedUnit {
    size_t char_start = 0;
    size_t char_end = 0;
    int64_t ph_start = 0;
    int64_t ph_end = 0;
    std::vector<PhonemeToken> tokens;
  };

  void EnsureBos(std::vector<PhonemeUpdate>& updates);
  void ReconcileZh(int64_t committed_count, std::vector<PhonemeUpdate>& updates);
  bool ReconcileEn(int64_t committed_count, std::vector<PhonemeUpdate>& updates,
                   bool final, bool next_is_break, const std::string& next_char);
  void ReconcileNumber(int64_t committed_count, std::vector<PhonemeUpdate>& updates,
                       bool final, const std::string& next_letter,
                       const std::string& unit);
  void FinalizeActive(int64_t committed_count, std::vector<PhonemeUpdate>& updates,
                      bool next_is_break, char32_t next_char);
  void StartEn(char32_t ch, int64_t committed_count, std::vector<PhonemeUpdate>& updates);
  void EmitRawAppend(const std::vector<PhonemeToken>& toks,
                     std::vector<PhonemeUpdate>& updates);
  void EmitTailReconcile(int64_t base_global_idx,
                         const std::vector<PhonemeToken>& old_tail,
                         const std::vector<PhonemeToken>& new_tail,
                         std::vector<PhonemeUpdate>& updates);
  void ProcessChar(char32_t ch, char32_t nxt, int64_t committed_count,
                   std::vector<PhonemeUpdate>& updates, std::vector<char32_t>& work);
  void NumFeed(char32_t ch, int64_t committed_count, std::vector<PhonemeUpdate>& updates,
               std::vector<char32_t>& work);
  void NumFinalize(int64_t committed_count, std::vector<PhonemeUpdate>& updates,
                   const std::string& next_letter);
  bool NumCanMergeDecadeS() const;
  std::string NumUnit() const;
  std::string NumDigitBody() const;
  bool NumBodyOpen() const;
  bool NumCanExtend() const;
  // 字母后缀试探：返回 (是否合法前缀, 是否已是完整后缀)
  std::pair<bool, bool> NumSuffixOk(const std::string& cand) const;
  bool EnCanTakeDot() const;

  const LexiconFrontend& fe_;
  std::string default_lang_ = "bilingual";
  std::string utf8_carry_;  // Handles split multi-byte UTF-8 sequences across chunks
  bool bos_emitted_ = false;
  bool finished_ = false;
  int64_t pending_bound_ = 4;
  int64_t total_emitted_ = 0;
  bool seen_zh_ = false;
  bool seen_en_ = false;
  bool pending_hash_ = false;  // Tracks '#' for '#1'.. '#4' prosody markers
  std::string num_prefix_;     // 数字前挂起的符号（- + ± ￥ $ € £）

  ActiveMode active_mode_ = ActiveMode::kNone;

  // Active Chinese span state
  int64_t zh_first_bound_ = 4;
  std::vector<char32_t> zh_chars_;
  std::vector<EmittedUnit> zh_units_;

  // Active English word state
  int64_t en_first_bound_ = 4;
  std::string en_word_;  // ASCII letters / ' / - / .（缩写）
  int64_t en_ph_start_ = 0;
  std::vector<PhonemeToken> en_emitted_;
  bool en_spell_ = false;        // 紧跟数字的 am / pm 按字母读
  bool en_dot_space_ = false;    // 带句点的缩写之后已经跨过空格
  bool en_cap_a_space_ = false;  // 句首 "A" 之后已经跨过空格
  int32_t en_clause_words_ = 0;  // 当前英文子句词计数（流式 boundary_id=3）

  // Active number state (emitted once finalized; zh unit suffix folded in)
  int64_t num_first_bound_ = 4;
  bool num_is_zh_ = true;
  bool num_no_liang_ = false;
  std::string num_raw_;   // 数字表达式原文（前缀 + 数字/分隔符 + 已并入后缀）
  std::string num_tail_;  // 正试探的尾部字符（英文后缀前缀或中文量词前缀）
  int64_t num_ph_start_ = 0;
  std::vector<PhonemeToken> num_emitted_;
  bool prev_was_number_ = false;

  // Stats
  int64_t speculative_emits_ = 0;
  int64_t patches_emitted_ = 0;
  int64_t patches_clipped_ = 0;
};

}  // namespace aethertts

#endif  // AETHERTTS_LEXICON_FRONTEND_H_
