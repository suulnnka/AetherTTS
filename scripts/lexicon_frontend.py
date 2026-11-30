#!/usr/bin/env python3
"""
AetherTTS 零第三方依赖纯标准库双语静态词典前端 + 零延迟推测式流式前端。

特点（与 C++17 核心 cpp/src/lexicon_frontend.cpp 保持完全一致的算法与协议）：
1. 推理期彻底移除 jieba / pypinyin / g2p_en / nltk 依赖，仅使用 Python 标准库读取
   由 scripts/build_lexicon.py 离线编译的 TSV 静态词典（zh_chars.tsv / zh_words.tsv / en_words.tsv）。
2. 内置与 jieba 数学等价的 DAG 动态规划分词 + 多音词表覆盖 + 儿化 / 一不 / 三声变调 + 韵律边界。
3. SpeculativeStreamingFrontend 实现 **0 字前端延迟**：
   - 中文字符随到随发音素，不再在前端 queue 住 2 个字；
   - 后续字符到达后若改变多音字/变调/儿化/词界或数字/英文词，则发出 ("patch", from_global_idx, ...)
     通知下游修改仍停留在 L=8 前瞻缓存中的未提交音素；
   - 通过「原子音节提交屏障 (ph_start < committed_count)」冻结已提交音节，永不改动已生成语音，
     也绝不会造成半个音节被截断破坏。
"""
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ZH_INITIALS = [
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
]
ZH_FINALS_BASE = [
    "a", "o", "e", "i", "ii", "iii", "u", "v", "er",
    "ai", "ei", "ao", "ou", "ia", "ie", "ua", "uo", "ve",
    "iao", "iou", "uai", "uei",
    "an", "en", "in", "vn", "ang", "eng", "ing", "ong",
    "ian", "uan", "van", "uen", "iang", "uang", "ueng", "iong",
]
EN_ARPABET = [
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2",
    "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH",
    "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH",
    "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG",
    "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH",
    "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH",
]
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", ",", ".", "?", "!", ";", ":"]

_Y_RESTORE = {
    "u": "v", "ue": "ve", "uan": "van", "un": "vn",
    "a": "ia", "e": "ie", "ao": "iao", "ou": "iou",
    "an": "ian", "ang": "iang", "ong": "iong",
}
_W_RESTORE = {
    "a": "ua", "o": "uo", "ai": "uai", "ei": "uei",
    "an": "uan", "en": "uen", "ang": "uang", "eng": "ueng",
}
_ABBREV_RESTORE = {"iu": "iou", "ui": "uei", "un": "uen"}
_NASAL_SYL_MAP = {"hm": ("h", "en"), "hng": ("h", "eng"), "m": ("m", "u"), "n": ("n", "en"), "ng": ("n", "eng")}
_ENCLITIC_PARTICLES = {"的", "地", "得", "了", "着", "过", "们"}
_EN_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
NON_ERHUA_WORDS = {
    "儿童", "儿子", "儿女", "儿科", "儿歌", "儿媳", "儿孙", "儿戏", "儿时", "儿茶",
    "而且", "而后", "而是", "而今", "而已", "耳朵", "耳垂", "耳机", "耳光", "耳目",
    "女儿", "孤儿", "婴儿", "幼儿", "少儿", "新生儿", "胎儿", "产儿", "健儿", "宠儿",
    "男儿", "小儿", "育儿", "托儿", "哈尔滨", "首尔", "尼泊尔", "华尔街", "诺贝尔",
    "高尔夫", "马尔代夫", "阿尔法", "爱尔兰", "威尔士", "墨尔本", "荷尔蒙", "达尔文",
}

_ZH_INITIALS_DESC = sorted(ZH_INITIALS, key=len, reverse=True)
_DIGITS_ZH = set("零一二三四五六七八九十百千万亿")
_YI_KEEP_PREV = {"第", "唯", "统", "初", "十", "零"}
_YI_KEEP_NEXT = {"月", "号", "楼", "班", "路", "年"}
_YI_DIGIT_EXEMPT = {"一", "般", "起", "直", "定", "下", "样", "切", "致", "共", "点", "会"}
_PUNC_MAP = {"，": ",", "。": ".", "？": "?", "！": "!", "；": ";", "：": ":", "、": ",", "—": ",", "…": "."}
_PUNC_SET = set(",.?!;:")


@dataclass
class SyllableUnit:
    char_start: int
    char_end: int
    tokens: List[Tuple[int, int, int]]  # [(pid, lid, bid), ...]


@dataclass
class _EmittedUnit:
    char_start: int
    char_end: int
    ph_start: int
    ph_end: int
    tokens: List[Tuple[int, int, int]]


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF


def _normalize_char(ch: str) -> str:
    o = ord(ch)
    if 0xFF01 <= o <= 0xFF5E:
        ch = chr(o - 0xFEE0)
    elif o == 0x3000:
        return " "
    return _PUNC_MAP.get(ch, ch)


class LexiconPhonemeFrontend:
    """纯标准库静态词典双语前端（零 jieba / pypinyin / g2p_en 依赖）。"""

    def __init__(
        self,
        lexicon_dir: Path,
        vocab: Optional[Sequence[str]] = None,
        default_lang: str = "bilingual",
    ):
        if vocab is None:
            vocab_list = list(SPECIAL_TOKENS)
            vocab_list += [f"zh_{ini}" for ini in ZH_INITIALS]
            for fin in ZH_FINALS_BASE:
                for tone in ("1", "2", "3", "4", "5"):
                    vocab_list.append(f"zh_{fin}{tone}")
            vocab_list.append("zh_er_coda")
            vocab_list += [f"en_{ph}" for ph in EN_ARPABET]
        else:
            vocab_list = list(vocab)
        self.vocab = vocab_list
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.id2tok = {i: t for i, t in enumerate(self.vocab)}
        self.pad_id = self.tok2id["<pad>"]
        self.bos_id = self.tok2id["<bos>"]
        self.eos_id = self.tok2id["<eos>"]
        self.unk_id = self.tok2id["<unk>"]

        self.lexicon_dir = Path(lexicon_dir).expanduser().resolve()
        self.default_lang = str(default_lang or "bilingual").lower()
        self.zh_char_py: Dict[str, str] = {}
        self.zh_char_freq: Dict[str, int] = {}
        self.zh_words: Dict[str, Tuple[int, Optional[List[str]]]] = {}
        self.zh_prefixes = set()
        self.max_word_len = 2
        self.en_words: Dict[str, List[str]] = {}
        self.log_total_freq = 1.0
        self._load_lexicons()

    def _load_lexicons(self):
        total_freq = 0.0
        chars_p = self.lexicon_dir / "zh_chars.tsv"
        words_p = self.lexicon_dir / "zh_words.tsv"
        en_p = self.lexicon_dir / "en_words.tsv"

        has_zh = chars_p.exists() and words_p.exists()
        has_en = en_p.exists()
        if not has_zh and not has_en:
            raise FileNotFoundError(
                f"未找到静态词典文件 ({chars_p}/{words_p} 或 {en_p})，请先运行: "
                f"python scripts/build_lexicon.py --out-dir {self.lexicon_dir}"
            )

        if has_zh:
            with open(chars_p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 3:
                        continue
                    ch, fr, py = parts[0], max(1, int(parts[1])), parts[2]
                    self.zh_char_py[ch] = py
                    self.zh_char_freq[ch] = fr
                    total_freq += fr

            with open(words_p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 2:
                        continue
                    w = parts[0]
                    fr = max(1, int(parts[1]))
                    ov = parts[2].split() if len(parts) >= 3 and parts[2] else None
                    self.zh_words[w] = (fr, ov)
                    total_freq += fr
                    if len(w) > self.max_word_len:
                        self.max_word_len = len(w)
                    for k in range(1, len(w) + 1):
                        self.zh_prefixes.add(w[:k])

        self.log_total_freq = math.log(max(total_freq, 1.0))

        if has_en:
            with open(en_p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        self.en_words[parts[0]] = parts[1].split()

        if self.default_lang in ("bilingual", "auto"):
            if has_en and not has_zh:
                self.default_lang = "en"
            elif has_zh and not has_en:
                self.default_lang = "zh"
            else:
                self.default_lang = "bilingual"

    def segment_zh(self, span: str) -> List[Tuple[int, int]]:
        n = len(span)
        if n == 0:
            return []
        dp = [float("-inf")] * (n + 1)
        nxt = [n] * n
        dp[n] = 0.0
        log_tot = self.log_total_freq
        prefixes = self.zh_prefixes
        words = self.zh_words
        char_freq = self.zh_char_freq
        max_len = self.max_word_len

        for idx in range(n - 1, -1, -1):
            fr = char_freq.get(span[idx], 1)
            best = math.log(fr) - log_tot + dp[idx + 1]
            best_end = idx + 1
            lim = min(n, idx + max_len)
            for j in range(idx + 1, lim):
                cand = span[idx : j + 1]
                if cand not in prefixes:
                    break
                ent = words.get(cand)
                if ent is not None:
                    sc = math.log(ent[0]) - log_tot + dp[j + 1]
                    if sc > best:
                        best = sc
                        best_end = j + 1
            dp[idx] = best
            nxt[idx] = best_end

        out = []
        cur = 0
        while cur < n:
            e = nxt[cur] if nxt[cur] > cur else cur + 1
            out.append((cur, e))
            cur = e
        return out

    @staticmethod
    def _split_zh_syllable(syl: str) -> List[str]:
        syl = syl.strip().lower().replace("ü", "v").replace("u:", "v").replace("ê", "e")
        if not syl:
            return []
        tone = syl[-1] if syl[-1] in "12345" else "5"
        body = syl[:-1] if syl[-1] in "12345" else syl
        if not body:
            return []
        if body in _NASAL_SYL_MAP:
            ini_n, fin_n = _NASAL_SYL_MAP[body]
            return [f"zh_{ini_n}", f"zh_{fin_n}{tone}"]
        has_erhua = False
        if len(body) > 1 and body.endswith("r") and body != "er":
            has_erhua = True
            body = body[:-1]
        if body == "er":
            return [f"zh_er{tone}"]
        ini = ""
        for cand in _ZH_INITIALS_DESC:
            if body.startswith(cand) and len(body) > len(cand):
                ini = cand
                body = body[len(cand) :]
                break
        if body == "i":
            if ini in ("z", "c", "s"):
                body = "ii"
            elif ini in ("zh", "ch", "sh", "r"):
                body = "iii"
        elif ini == "y" and body in _Y_RESTORE:
            body = _Y_RESTORE[body]
        elif ini == "w" and body in _W_RESTORE:
            body = _W_RESTORE[body]
        elif ini in ("j", "q", "x") and body in ("u", "ue", "uan", "un"):
            body = {"u": "v", "ue": "ve", "uan": "van", "un": "vn"}[body]
        elif ini in ("n", "l") and body == "ue":
            body = "ve"
        elif body in _ABBREV_RESTORE:
            body = _ABBREV_RESTORE[body]
        toks = []
        if ini:
            toks.append(f"zh_{ini}")
        toks.append(f"zh_{body}{tone}")
        if has_erhua:
            toks.append("zh_er_coda")
        return toks

    @staticmethod
    def _is_lexical_non_erhua(span: str, idx: int) -> bool:
        if idx <= 0 or span[idx] != "儿":
            return True
        for wlen in (3, 2):
            for st in range(max(0, idx - wlen + 1), min(len(span) - wlen + 1, idx + 1)):
                if span[st : st + wlen] in NON_ERHUA_WORDS:
                    return True
        return False

    def zh_span_to_units(self, span: str, first_bound: int = 4) -> List[SyllableUnit]:
        n = len(span)
        if n == 0:
            return []
        segs = self.segment_zh(span)
        raw_pys = [""] * n
        for s0, s1 in segs:
            filled = False
            if s1 - s0 >= 2:
                ent = self.zh_words.get(span[s0:s1])
                if ent is not None and ent[1] is not None and len(ent[1]) == (s1 - s0):
                    for k, py in enumerate(ent[1]):
                        raw_pys[s0 + k] = py
                    filled = True
            if not filled:
                for k in range(s0, s1):
                    raw_pys[k] = self.zh_char_py.get(span[k], "")

        # 儿化合并并记录字符索引区间
        m_spans: List[Tuple[int, int]] = []
        m_chars: List[str] = []
        m_pys: List[str] = []
        i = 0
        while i < n:
            ch, py = span[i], raw_pys[i]
            if (
                i + 1 < n
                and span[i + 1] == "儿"
                and raw_pys[i + 1] in ("er2", "er5")
                and not py.startswith("er")
                and not self._is_lexical_non_erhua(span, i + 1)
            ):
                tone = py[-1] if py and py[-1] in "12345" else "5"
                base = py[:-1] if py and py[-1] in "12345" else py
                m_spans.append((i, i + 2))
                m_chars.append(ch + "儿")
                m_pys.append(f"{base}r{tone}")
                i += 2
            else:
                m_spans.append((i, i + 1))
                m_chars.append(ch)
                m_pys.append(py)
                i += 1

        n_syls = len(m_pys)
        # A-一-A / A-不-A 轻声
        for k in range(1, n_syls - 1):
            if m_chars[k] in ("一", "不") and m_chars[k - 1] == m_chars[k + 1] and m_pys[k]:
                m_pys[k] = m_pys[k][:-1] + "5"

        # 一 / 不 变调
        for k in range(n_syls):
            ch = m_chars[k]
            if ch == "不" and m_pys[k].startswith("bu") and k + 1 < n_syls:
                nxt_t = m_pys[k + 1][-1] if m_pys[k + 1] else ""
                if nxt_t == "4" and m_pys[k][-1] != "5":
                    m_pys[k] = "bu2"
            elif ch == "一" and m_pys[k].startswith("yi") and m_pys[k][-1] != "5":
                prev_c = m_chars[k - 1][-1] if k > 0 else ""
                next_c = m_chars[k + 1][0] if k + 1 < n_syls else ""
                if (
                    k + 1 >= n_syls
                    or prev_c in _YI_KEEP_PREV
                    or next_c in _YI_KEEP_NEXT
                    or (next_c in _DIGITS_ZH and next_c not in _YI_DIGIT_EXEMPT)
                ):
                    m_pys[k] = "yi1"
                else:
                    nxt_t = m_pys[k + 1][-1] if m_pys[k + 1] else ""
                    if nxt_t == "4":
                        m_pys[k] = "yi2"
                    elif nxt_t in ("1", "2", "3"):
                        m_pys[k] = "yi4"

        syl_of_char = [0] * n
        for si, (c0, c1) in enumerate(m_spans):
            for ci in range(c0, c1):
                syl_of_char[ci] = si

        word_spans: List[Tuple[int, int]] = []
        word_start_syls = set()
        for c0, c1 in segs:
            if c0 < n:
                s0 = syl_of_char[c0]
                s1 = syl_of_char[min(c1 - 1, n - 1)] + 1
                if not word_spans or s0 >= word_spans[-1][1]:
                    word_spans.append((s0, s1))
                else:
                    word_spans[-1] = (word_spans[-1][0], max(word_spans[-1][1], s1))
                if span[c0:c1] not in _ENCLITIC_PARTICLES:
                    if c0 == 0 or syl_of_char[c0] != syl_of_char[c0 - 1]:
                        word_start_syls.add(s0)

        def _sandhi_run(lo: int, hi: int):
            rlen = hi - lo
            if rlen == 2:
                m_pys[lo] = m_pys[lo][:-1] + "2"
            elif rlen == 3:
                m_pys[lo] = m_pys[lo][:-1] + "2"
                m_pys[lo + 1] = m_pys[lo + 1][:-1] + "2"
            elif rlen >= 4:
                pos = lo
                while hi - pos > 3:
                    m_pys[pos] = m_pys[pos][:-1] + "2"
                    pos += 2
                if hi - pos == 3:
                    m_pys[pos] = m_pys[pos][:-1] + "2"
                    m_pys[pos + 1] = m_pys[pos + 1][:-1] + "2"
                elif hi - pos == 2:
                    m_pys[pos] = m_pys[pos][:-1] + "2"

        locked = [False] * n_syls
        for s0, s1 in word_spans:
            if s1 - s0 >= 2:
                k = s0
                while k < s1:
                    if not m_pys[k].endswith("3"):
                        k += 1
                        continue
                    r_end = k + 1
                    while r_end < s1 and m_pys[r_end].endswith("3"):
                        r_end += 1
                    if r_end - k >= 2:
                        _sandhi_run(k, r_end)
                        for li in range(k, r_end):
                            locked[li] = True
                    k = r_end

        k = 0
        while k < n_syls:
            if locked[k] or not m_pys[k].endswith("3"):
                k += 1
                continue
            r_end = k + 1
            while r_end < n_syls and (not locked[r_end]) and m_pys[r_end].endswith("3"):
                r_end += 1
            if r_end - k >= 2:
                _sandhi_run(k, r_end)
            elif r_end < n_syls and m_pys[r_end].endswith("3"):
                m_pys[k] = m_pys[k][:-1] + "2"
            k = r_end

        phrase_start_syls = set()
        if n_syls >= 9:
            last_phr = 0
            for ws in sorted(word_start_syls):
                if ws > 0 and (ws - last_phr) >= 5 and (n_syls - ws) >= 3:
                    phrase_start_syls.add(ws)
                    last_phr = ws

        units: List[SyllableUnit] = []
        for idx, syl in enumerate(m_pys):
            phs = self._split_zh_syllable(syl)
            toks: List[Tuple[int, int, int]] = []
            if phs:
                if idx == 0:
                    b0 = first_bound
                elif idx in phrase_start_syls:
                    b0 = 3
                elif idx in word_start_syls:
                    b0 = 2
                else:
                    b0 = 1
                for pi, ph in enumerate(phs):
                    toks.append((self.tok2id.get(ph, self.unk_id), 1, b0 if pi == 0 else 0))
            c0, c1 = m_spans[idx]
            units.append(SyllableUnit(c0, c1, toks))
        return units

    def en_word_to_tokens(self, word: str, first_bound: int = 4) -> List[Tuple[int, int, int]]:
        low = word.lower()
        phs: List[str] = []

        def _lookup(k: str) -> bool:
            ent = self.en_words.get(k)
            if not ent:
                return False
            for p in ent:
                t = f"en_{p}"
                if t in self.tok2id:
                    phs.append(t)
            return bool(phs)

        if not _lookup(low) and "-" in low:
            for part in low.split("-"):
                if part:
                    _lookup(part)
        if not phs and len(low) > 2 and low.endswith("'s"):
            if _lookup(low[:-2]):
                phs.append("en_Z")
        if not phs:
            fb = {"a": "AE1", "e": "EH1", "i": "IH1", "o": "AA1", "u": "AH1"}
            for ch in low:
                ap = fb.get(ch, ch.upper() if "a" <= ch <= "z" else "")
                if ap and f"en_{ap}" in self.tok2id:
                    phs.append(f"en_{ap}")
        return [(self.tok2id.get(ph, self.unk_id), 2, first_bound if i == 0 else 0) for i, ph in enumerate(phs)]

    @staticmethod
    def _num_to_zh(num_str: str) -> str:
        digits = "零一二三四五六七八九"
        if "." in num_str:
            int_p, dec_p = num_str.split(".", 1)
            return LexiconPhonemeFrontend._num_to_zh(int_p or "0") + "点" + "".join(
                digits[int(c)] for c in dec_p if c.isdigit()
            )
        if not num_str:
            return ""
        if len(num_str) > 9:
            return "".join(digits[int(c)] for c in num_str if c.isdigit())
        n = int(num_str)
        if len(num_str) == 4 and 1900 <= n <= 2099:
            return "".join(digits[int(c)] for c in num_str)
        if n == 0:
            return "零"
        if n < 10:
            return digits[n]
        if n < 20:
            return "十" + ("" if n == 10 else digits[n % 10])
        if n < 100:
            return digits[n // 10] + "十" + ("" if n % 10 == 0 else digits[n % 10])
        if n < 1000:
            rem = n % 100
            if rem == 0:
                return digits[n // 100] + "百"
            if rem < 10:
                return digits[n // 100] + "百零" + digits[rem]
            return digits[n // 100] + "百" + digits[rem // 10] + "十" + ("" if rem % 10 == 0 else digits[rem % 10])
        return "".join(digits[int(c)] for c in num_str if c.isdigit())

    @staticmethod
    def _int_to_en(n: int) -> str:
        if n == 0:
            return "zero"
        if n >= 10 ** 12:
            return " ".join(_EN_ONES[int(c)] for c in str(n))

        def _three(v: int) -> str:
            if v < 20:
                return _EN_ONES[v]
            if v < 100:
                return _EN_TENS[v // 10] + ("" if v % 10 == 0 else " " + _EN_ONES[v % 10])
            return _EN_ONES[v // 100] + " hundred" + ("" if v % 100 == 0 else " " + _three(v % 100))

        parts = []
        for i, scale in enumerate(("", " thousand", " million", " billion")):
            v = (n // (1000 ** i)) % 1000
            if v:
                parts.append(_three(v) + scale)
        return " ".join(reversed(parts))

    def normalize_zh_number(self, num_str: str, is_percent: bool = False) -> str:
        body = self._num_to_zh(num_str)
        return ("百分之" + body) if is_percent else body

    def normalize_en_number(self, num_str: str, is_percent: bool = False) -> str:
        if "." in num_str:
            int_p, dec_p = num_str.split(".", 1)
            out = self._int_to_en(int(int_p or "0")) + " point " + " ".join(
                _EN_ONES[int(c)] for c in dec_p if c.isdigit()
            )
        else:
            out = self._int_to_en(int(num_str or "0"))
        return (out + " percent") if is_percent else out

    def text_to_ids(self, text: str, default_lang: Optional[str] = None) -> Tuple[List[int], List[int], List[int]]:
        """完整句离线转换（与 SpeculativeStreamingFrontend 共享同一套规则）。"""
        sfe = SpeculativeStreamingFrontend(self, default_lang=default_lang or self.default_lang)
        buf: List[Tuple[int, int, int]] = []
        for op in sfe.push_text(text, committed_count=0) + sfe.finish(committed_count=0):
            if op[0] == "append":
                buf.extend(op[1])
            else:
                _, idx, toks = op
                del buf[max(0, idx) :]
                buf.extend(toks)
        pids = [t[0] for t in buf]
        lids = [t[1] for t in buf]
        bids = [t[2] for t in buf]
        return pids, lids, bids


class SpeculativeStreamingFrontend:
    """零延迟推测式流式前端（与 C++ SpeculativeStreamingFrontend 算法 100% 一致）。

    返回增量操作列表：
      - ("append", [(pid, lid, bid), ...])
      - ("patch", from_global_idx, [(pid, lid, bid), ...])
    """

    def __init__(self, frontend: LexiconPhonemeFrontend, default_lang: Optional[str] = None):
        self.fe = frontend
        self.default_lang = str(default_lang or getattr(frontend, "default_lang", "bilingual")).lower()
        self.reset()

    def reset(self):
        self.bos_emitted = False
        self.finished = False
        self.pending_bound = 4
        self.total_emitted = 0
        self.seen_zh = False
        self.seen_en = False
        self.pending_hash = False

        self.active_mode = None  # None | "zh" | "en" | "num"
        self.zh_first_bound = 4
        self.zh_chars: List[str] = []
        self.zh_units: List[_EmittedUnit] = []

        self.en_first_bound = 4
        self.en_word = ""
        self.en_ph_start = 0
        self.en_emitted: List[Tuple[int, int, int]] = []

        self.num_first_bound = 4
        self.num_is_zh = True
        self.num_str = ""
        self.num_has_percent = False
        self.num_ph_start = 0
        self.num_emitted: List[Tuple[int, int, int]] = []

        self.speculative_emits = 0
        self.patches_emitted = 0
        self.patches_clipped = 0

    def _ensure_bos(self, updates: list):
        if not self.bos_emitted:
            self.bos_emitted = True
            self._emit_append([(self.fe.bos_id, 0, 0)], updates)

    def _emit_append(self, toks: List[Tuple[int, int, int]], updates: list):
        if not toks:
            return
        if updates and updates[-1][0] == "append":
            updates[-1][1].extend(toks)
        else:
            updates.append(("append", list(toks)))
        self.total_emitted += len(toks)

    def _emit_tail_reconcile(
        self,
        base_global_idx: int,
        old_tail: List[Tuple[int, int, int]],
        new_tail: List[Tuple[int, int, int]],
        updates: list,
    ):
        lcp = 0
        min_len = min(len(old_tail), len(new_tail))
        while lcp < min_len and old_tail[lcp] == new_tail[lcp]:
            lcp += 1
        if lcp == len(old_tail):
            if lcp < len(new_tail):
                self._emit_append(new_tail[lcp:], updates)
                self.speculative_emits += 1
            return
        diff_global = base_global_idx + lcp
        updates.append(("patch", diff_global, list(new_tail[lcp:])))
        self.total_emitted = diff_global + (len(new_tail) - lcp)
        self.patches_emitted += 1

    def _reconcile_zh(self, committed_count: int, updates: list):
        if not self.zh_chars:
            return
        freeze_units = 0
        while freeze_units < len(self.zh_units) and self.zh_units[freeze_units].ph_start < committed_count:
            freeze_units += 1

        freeze_char_idx = self.zh_units[freeze_units - 1].char_end if freeze_units > 0 else 0
        freeze_ph_start = (
            self.zh_units[freeze_units - 1].ph_end
            if freeze_units > 0
            else (self.total_emitted if not self.zh_units else self.zh_units[0].ph_start)
        )

        span = "".join(self.zh_chars)
        full_units = self.fe.zh_span_to_units(span, first_bound=self.zh_first_bound)

        if freeze_units > 0:
            for i in range(min(freeze_units, len(full_units))):
                if (
                    full_units[i].char_start != self.zh_units[i].char_start
                    or full_units[i].char_end != self.zh_units[i].char_end
                    or full_units[i].tokens != self.zh_units[i].tokens
                ):
                    self.patches_clipped += 1
                    break

        old_tail: List[Tuple[int, int, int]] = []
        for u in self.zh_units[freeze_units:]:
            old_tail.extend(u.tokens)

        new_units: List[_EmittedUnit] = list(self.zh_units[:freeze_units])
        new_tail: List[Tuple[int, int, int]] = []
        cursor = freeze_ph_start

        for u in full_units:
            if u.char_start < freeze_char_idx:
                if u.char_end > freeze_char_idx:
                    sub = self.fe.zh_span_to_units(span[freeze_char_idx : u.char_end], first_bound=1)
                    for su in sub:
                        eu = _EmittedUnit(
                            freeze_char_idx + su.char_start,
                            freeze_char_idx + su.char_end,
                            cursor,
                            cursor + len(su.tokens),
                            su.tokens,
                        )
                        new_tail.extend(eu.tokens)
                        cursor = eu.ph_end
                        new_units.append(eu)
                continue
            eu = _EmittedUnit(u.char_start, u.char_end, cursor, cursor + len(u.tokens), u.tokens)
            new_tail.extend(eu.tokens)
            cursor = eu.ph_end
            new_units.append(eu)

        self._emit_tail_reconcile(freeze_ph_start, old_tail, new_tail, updates)
        self.zh_units = new_units

    def _reconcile_en(self, committed_count: int, updates: list):
        if not self.en_word:
            return
        new_toks = self.fe.en_word_to_tokens(self.en_word, first_bound=self.en_first_bound)
        if not self.en_emitted:
            self.en_ph_start = self.total_emitted
            self._emit_append(new_toks, updates)
            self.en_emitted = new_toks
            self.speculative_emits += 1
            return
        if self.en_ph_start < committed_count:
            if new_toks != self.en_emitted:
                self.patches_clipped += 1
            return
        self._emit_tail_reconcile(self.en_ph_start, self.en_emitted, new_toks, updates)
        self.en_emitted = new_toks

    def _reconcile_number(self, committed_count: int, updates: list):
        if not self.num_str:
            return
        new_toks: List[Tuple[int, int, int]] = []
        if self.num_is_zh:
            zh_num = self.fe.normalize_zh_number(self.num_str, self.num_has_percent)
            for u in self.fe.zh_span_to_units(zh_num, first_bound=self.num_first_bound):
                new_toks.extend(u.tokens)
        else:
            en_num = self.fe.normalize_en_number(self.num_str, self.num_has_percent)
            b = self.num_first_bound
            for w in en_num.split():
                new_toks.extend(self.fe.en_word_to_tokens(w, first_bound=b))
                b = 2
        if not self.num_emitted:
            self.num_ph_start = self.total_emitted
            self._emit_append(new_toks, updates)
            self.num_emitted = new_toks
            self.speculative_emits += 1
            return
        if self.num_ph_start < committed_count:
            if new_toks != self.num_emitted:
                self.patches_clipped += 1
            return
        self._emit_tail_reconcile(self.num_ph_start, self.num_emitted, new_toks, updates)
        self.num_emitted = new_toks

    def _finalize_active(self, committed_count: int = 0, updates: Optional[list] = None):
        if self.active_mode == "zh":
            self.zh_chars.clear()
            self.zh_units.clear()
            self.pending_bound = 2
        elif self.active_mode == "en":
            if updates is not None and self.en_word and not self.en_emitted:
                self._reconcile_en(committed_count, updates)
            self.en_word = ""
            self.en_emitted = []
            self.pending_bound = 2
        elif self.active_mode == "num":
            self.num_str = ""
            self.num_has_percent = False
            self.num_emitted = []
            self.pending_bound = 2
        self.active_mode = None

    def push_text(self, chunk: str, committed_count: int = 0) -> list:
        updates: list = []
        if self.finished or not chunk:
            return updates
        self._ensure_bos(updates)

        if not self.seen_zh and not self.seen_en:
            if any(_is_cjk(c) for c in chunk):
                self.seen_zh = True

        n = len(chunk)
        for i, raw_ch in enumerate(chunk):
            ch = _normalize_char(raw_ch)
            if self.pending_hash:
                self.pending_hash = False
                if ch in "1234":
                    self._finalize_active(committed_count, updates)
                    if ch != "4":
                        self.pending_bound = max(self.pending_bound, 2 + (ord(ch) - ord("1")))
                    continue
            if ch == "#":
                self.pending_hash = True
                continue

            if _is_cjk(ch):
                self.seen_zh = True
                if self.active_mode is not None and self.active_mode != "zh":
                    self._finalize_active(committed_count, updates)
                if self.active_mode != "zh":
                    self.active_mode = "zh"
                    self.zh_first_bound = self.pending_bound
                    self.zh_chars.clear()
                    self.zh_units.clear()
                self.zh_chars.append(ch)
                nxt_cjk = (i + 1 < n) and _is_cjk(_normalize_char(chunk[i + 1]))
                if not nxt_cjk:
                    self._reconcile_zh(committed_count, updates)
                continue

            if "0" <= ch <= "9":
                if self.active_mode != "num":
                    self._finalize_active(committed_count, updates)
                    self.active_mode = "num"
                    self.num_first_bound = self.pending_bound
                    if self.default_lang == "en" and not self.seen_zh:
                        self.num_is_zh = False
                    else:
                        self.num_is_zh = self.seen_zh or (not self.seen_en)
                    self.num_str = ""
                    self.num_has_percent = False
                    self.num_emitted = []
                self.num_str += ch
                nxt_cont = False
                if i + 1 < n:
                    nxt = _normalize_char(chunk[i + 1])
                    if ("0" <= nxt <= "9") or nxt == "%" or (nxt == "." and "." not in self.num_str):
                        nxt_cont = True
                if not nxt_cont:
                    self._reconcile_number(committed_count, updates)
                continue

            if self.active_mode == "num":
                if ch == "%" and not self.num_has_percent:
                    self.num_has_percent = True
                    self._reconcile_number(committed_count, updates)
                    self._finalize_active(committed_count, updates)
                    continue
                if ch == "." and "." not in self.num_str:
                    if i + 1 < n and "0" <= _normalize_char(chunk[i + 1]) <= "9":
                        self.num_str += "."
                        continue
                self._finalize_active(committed_count, updates)

            if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or (self.active_mode == "en" and ch in ("'", "-")):
                self.seen_en = True
                if self.active_mode != "en":
                    self._finalize_active(committed_count, updates)
                    self.active_mode = "en"
                    self.en_first_bound = self.pending_bound
                    self.en_word = ""
                    self.en_emitted = []
                self.en_word += ch
                if i + 1 < n:
                    nxt = _normalize_char(chunk[i + 1])
                    if not (("a" <= nxt <= "z") or ("A" <= nxt <= "Z") or nxt in ("'", "-")):
                        self._reconcile_en(committed_count, updates)
                continue

            if ch in _PUNC_SET:
                self._finalize_active(committed_count, updates)
                pid = self.fe.tok2id.get(ch, self.fe.unk_id)
                if pid != self.fe.unk_id:
                    self._emit_append([(pid, 0, 0)], updates)
                self.pending_bound = 4
                continue

            if self.active_mode in ("en", "num"):
                self._finalize_active(committed_count, updates)

        return updates

    def finish(self, committed_count: int = 0) -> list:
        updates: list = []
        if self.finished:
            return updates
        self._ensure_bos(updates)
        if self.active_mode == "zh" and self.zh_chars:
            self._reconcile_zh(committed_count, updates)
        elif self.active_mode == "en" and self.en_word:
            self._reconcile_en(committed_count, updates)
        elif self.active_mode == "num" and self.num_str:
            self._reconcile_number(committed_count, updates)
        self._finalize_active(committed_count, updates)
        self._emit_append([(self.fe.eos_id, 0, 0)], updates)
        self.finished = True
        return updates
