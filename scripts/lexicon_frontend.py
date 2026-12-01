#!/usr/bin/env python3
"""
AetherTTS 零第三方依赖纯标准库双语静态词典前端 + 零延迟推测式流式前端。

特点（与 C++17 核心 cpp/src/lexicon_frontend.cpp 保持完全一致的算法与协议）：
1. 推理期彻底移除 jieba / pypinyin / g2p_en / nltk 依赖，仅使用 Python 标准库读取
   由 scripts/build_lexicon.py 离线编译的 TSV 静态词典（zh_chars.tsv / zh_words.tsv / en_words.tsv，
   以及可选的人工维护补充词典 en_extra.tsv）。
2. 内置与 jieba 数学等价的 DAG 动态规划分词 + 多音词表覆盖 + 儿化 / 一不 / 三声变调 + 韵律边界。
3. 内置中英文本正则化 (TN)：基数 / 小数 / 千分位 / 正负号 / 百分比 / 时间 / 日期 / 区间 / 比分 / 分数 /
   序数 / 年代 / 电话号码逐位 / 货币 / 温度，以及紧跟数字的中文量词（含 "2" 读 "两"）。
4. 英文：缩写展开 (mr. / e.g. / u.s.)、全大写缩略词按字母读、驼峰词切分 (ChatGPT -> chat + GPT)、
   标准字母名、OOV 词按词典复合切分，最后才退化为逐字母拼读。
5. SpeculativeStreamingFrontend 实现 **0 字前端延迟**：
   - 中文字符随到随发音素，不再在前端 queue 住 2 个字；
   - 数字 / 时间等表达式整体作为一个可重解析单元，随字符到达逐步推测发射（"12:" -> "12:3" -> "12:30"），
     后续字符改变读法时向未提交的前瞻缓冲发送 ("patch", from_global_idx, ...)；
   - 通过「原子音节提交屏障 (ph_start < committed_count)」冻结已提交音节，永不改动已生成语音。
"""
import math
import re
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
_PUNC_MAP = {
    "，": ",", "。": ".", "？": "?", "！": "!", "；": ";", "：": ":", "、": ",", "—": ",", "…": ".",
    "−": "-", "–": "-", "―": "-", "’": "'", "‘": "'", "¥": "￥",
}
_PUNC_SET = set(",.?!;:")

# ---------------------------------------------------------------------------
# 英文数字词表（与 scripts/text_frontend.py 训练期规则同源）
# ---------------------------------------------------------------------------
_EN_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_SCALES = ["", " thousand", " million", " billion", " trillion", " quadrillion", " quintillion"]
_EN_ORD_SMALL = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth"}
_EN_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
# 标准字母名（与 CMUdict 单字母词条一致；"a" 取字母名而非冠词）
_EN_LETTER_NAMES = {
    "a": "EY1", "b": "B IY1", "c": "S IY1", "d": "D IY1", "e": "IY1", "f": "EH1 F", "g": "JH IY1",
    "h": "EY1 CH", "i": "AY1", "j": "JH EY1", "k": "K EY1", "l": "EH1 L", "m": "EH1 M", "n": "EH1 N",
    "o": "OW1", "p": "P IY1", "q": "K Y UW1", "r": "AA1 R", "s": "EH1 S", "t": "T IY1", "u": "Y UW1",
    "v": "V IY1", "w": "D AH1 B AH0 L Y UW0", "x": "EH1 K S", "y": "W AY1", "z": "Z IY1",
}
# 带句点缩写 -> 展开（键不含末尾句点；"e.g" / "i.e" / "a.m" / "p.m" 为多点形式）
_EN_ABBREV = {
    "mr": "mister", "mrs": "missus", "ms": "ms", "dr": "doctor", "prof": "professor", "vs": "versus",
    "etc": "et cetera", "inc": "incorporated", "ltd": "limited", "co": "company", "no": "number",
    "st": "street", "mt": "mount", "jr": "junior", "sr": "senior", "ave": "avenue", "blvd": "boulevard", "rd": "road",
    "ct": "court", "dept": "department", "approx": "approximately", "gov": "government", "hr": "hours",
    "jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june", "jul": "july",
    "aug": "august", "sep": "september", "sept": "september", "oct": "october", "nov": "november", "dec": "december",
    "e.g": "for example", "i.e": "that is", "a.m": "am", "p.m": "pm",
    "u.s": "us", "u.s.a": "usa", "u.k": "uk", "u.n": "un", "e.u": "eu", "d.c": "dc", "n.y": "ny",
    "ph.d": "phd", "m.d": "md", "b.a": "ba", "m.a": "ma", "m.b.a": "mba",
}
# 展开结果全是单字母的（u.s -> U S）按字母名读
_EN_ABBREV_SINGLE = {"us", "usa", "uk", "un", "eu", "dc", "ny", "phd", "md", "ba", "ma", "mba", "am", "pm"}
_EN_ABBREV_DOTTED = {"e.g", "i.e", "a.m", "p.m"}
_EN_ABBREV_NEEDS_NUMBER = {"no"}  # "no." 仅在后面紧跟数字时读 number
_EN_INITIALISM_PARTS = {"ph", "md", "dj", "mc", "vp"}  # Ph.D. / M.D. 中按字母读的 2 字母段
# 全大写且 ≤3 字母时仍应按字母读的常见缩略词（排除 IS/TO/GO/IN/ON/OR/AN 等普通虚词，避免全大写句子被逐字母拼读）
_EN_CAPS_COMMON_WORDS = {
    "us", "it", "am", "pm", "un", "id", "io", "qa", "pr", "ap", "ac", "bc", "ad", "bp", "ep", "lp",
    "er", "ms", "ba", "ma", "pa", "dj", "mc", "vp", "os", "ui", "ux", "ip", "tv", "pc", "cd", "ok",
    "uk", "eu", "dc", "ny", "hr", "ai",
}
# 英文长句流式韵律短语界 (boundary_id=3) 触发虚词（距离上次短语界 >=4 词时在词首标 3，训练与推理严格同源）
_EN_PHRASE_BREAK_WORDS = {
    "and", "but", "or", "because", "although", "though", "while", "when", "where",
    "which", "who", "whose", "with", "from", "into", "about", "after", "before",
    "until", "since", "through", "without", "during", "between", "against", "under",
    "however", "therefore", "whether",
}
# 缩写粘着词（'s / 're ...），仅在整词未命中词典时使用
_EN_CLITICS = {"d": "D", "ll": "AH0 L", "re": "ER0", "ve": "V", "m": "M"}
_EN_CLITIC_S_HIZ = ("s", "x", "z", "ch", "sh")  # 词干以这些结尾时 's 读 IH1 Z
_EN_SIBILANT_PHS = {"en_S", "en_Z", "en_SH", "en_ZH", "en_CH", "en_JH"}
_EN_VOICELESS_PHS = {"en_P", "en_T", "en_K", "en_F", "en_TH"}
_EN_NUM_SEPARATORS = ".,:/-~"

# ---------------------------------------------------------------------------
# 中文数字 / 单位表
# ---------------------------------------------------------------------------
_ZH_DIGIT_CHARS = "零一二三四五六七八九"
_ZH_SECTION_UNITS = ["", "万", "亿", "万亿"]
# 可紧跟在阿拉伯数字后面的中文量词 / 单位（流式前端做最长前缀匹配后并入同一音节串）
_ZH_NUM_UNITS = [
    "年", "月", "日", "号", "天", "周", "星期", "礼拜", "小时", "分钟", "分", "秒", "点", "时", "季度",
    "年度", "年代", "世纪", "点钟", "点半", "点多", "月份", "月底",
    "岁", "个", "位", "名", "只", "条", "辆", "艘", "架", "颗", "棵", "张", "把", "块", "家", "种", "次",
    "回", "遍", "间", "座", "份", "双", "对", "群", "排", "层", "楼", "期", "页", "章", "篇", "封", "桶",
    "瓶", "杯", "盒", "袋", "本", "支", "枚", "倍", "成", "折", "度", "元", "角", "毛", "斤", "克",
    "千克", "公斤", "吨", "米", "千米", "公里", "厘米", "毫米", "升", "毫升", "人", "届", "场", "部",
    "台", "套", "件", "顿", "道", "句", "字", "声", "下", "起", "票", "股", "个月", "周年",
    "万", "亿", "百", "千", "万人", "亿元", "万元", "万股",
]
_ZH_NUM_UNIT_SET = set(_ZH_NUM_UNITS)
_ZH_UNIT_PREFIXES = {u[:k] for u in _ZH_NUM_UNITS for k in range(1, len(u) + 1)}
_ZH_YEAR_UNITS = {"年", "年度", "年代"}
# 这些单位前面的 "2" 不读 "两"（二月 / 二日 / 二号 ...）
_ZH_NO_LIANG_UNITS = {"月", "日", "号", "世纪", "年度", "年代"}
# ≥3 位数字遇到这些单位时逐位读（1203室 / 302路）
_ZH_ID_UNITS = {"号", "室", "房", "座", "栋", "路", "线", "单元", "车厢"}
_ZH_TEMP = {"c": "摄氏度", "f": "华氏度", "deg": "度"}
_ZH_CUR = {"yuan": "元", "dollar": "美元", "euro": "欧元", "pound": "英镑"}
_EN_CUR = {"yuan": "yuan", "dollar": "dollar", "euro": "euro", "pound": "pound"}
_CUR_PREFIX = {"￥": "yuan", "¥": "yuan", "$": "dollar", "€": "euro", "£": "pound"}
_NUM_PREFIX_CHARS = "-+±￥¥$€£"
_TEMP_SUFFIX = {"℃": "°c", "℉": "°f", "°": "°"}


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
    return bool(ch) and 0x4E00 <= ord(ch[0]) <= 0x9FFF


def _is_digit(ch: str) -> bool:
    return bool(ch) and "0" <= ch[0] <= "9"


def _is_alpha(ch: str) -> bool:
    return bool(ch) and (("a" <= ch[0] <= "z") or ("A" <= ch[0] <= "Z"))


def _normalize_char(ch: str) -> str:
    o = ord(ch)
    if 0xFF01 <= o <= 0xFF5E:
        ch = chr(o - 0xFEE0)
    elif o == 0x3000:
        return " "
    return _PUNC_MAP.get(ch, ch)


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


# ---------------------------------------------------------------------------
# 数字读法：中文
# ---------------------------------------------------------------------------
def _zh_section(s: int) -> str:
    """1..9999 的四位段（一零一十 / 一千零一 ...）。"""
    d = _ZH_DIGIT_CHARS
    th, hu, te, on = s // 1000, (s // 100) % 10, (s // 10) % 10, s % 10
    out = ""
    if th:
        out += d[th] + "千"
    if hu:
        out += d[hu] + "百"
    elif th and (te or on) and not out.endswith("零"):
        out += "零"
    if te:
        out += d[te] + "十"
    elif (th or hu) and on and not out.endswith("零"):
        out += "零"
    if on:
        out += d[on]
    return out


_ZH_LIANG_POWERS = {200: "两百", 2000: "两千", 20000: "两万", 200000000: "两亿"}


def _zh_cardinal(n: int, liang: bool = False) -> str:
    """中文基数词（支持到万亿级）；liang=True 时 2 / 200 / 2000 / 2万 / 2亿 读 "两"。"""
    if n == 0:
        return "零"
    if n < 10:
        return "两" if (liang and n == 2) else _ZH_DIGIT_CHARS[n]
    if n < 20:
        return "十" + ("" if n == 10 else _ZH_DIGIT_CHARS[n % 10])
    if liang and n in _ZH_LIANG_POWERS:
        return _ZH_LIANG_POWERS[n]
    sections = []
    m = n
    while m > 0:
        sections.append(m % 10000)
        m //= 10000
    parts: List[str] = []
    for i in range(len(sections) - 1, -1, -1):
        s = sections[i]
        if s == 0:
            if parts and not parts[-1].endswith("零"):
                parts.append("零")
            continue
        if i < len(sections) - 1 and s < 1000 and parts and not parts[-1].endswith("零"):
            parts.append("零")
        sec = _zh_section(s)
        if i > 0 and 10 <= s < 20:
            sec = sec[1:]  # 十万 / 十五亿，不读 "一十万"
        parts.append(sec + _ZH_SECTION_UNITS[i])
    return "".join(parts).rstrip("零")


def _zh_digits(s: str) -> str:
    return "".join(_ZH_DIGIT_CHARS[int(c)] for c in s if _is_digit(c))


# ---------------------------------------------------------------------------
# 数字读法：英文
# ---------------------------------------------------------------------------
def _en_three(v: int) -> str:
    if v < 20:
        return _EN_ONES[v]
    if v < 100:
        return _EN_TENS[v // 10] + ("" if v % 10 == 0 else " " + _EN_ONES[v % 10])
    return _EN_ONES[v // 100] + " hundred" + ("" if v % 100 == 0 else " " + _en_three(v % 100))


def _en_cardinal(n: int) -> str:
    if n == 0:
        return "zero"
    if n >= 10 ** 21:
        return " ".join(_EN_ONES[int(c)] for c in str(n))
    parts = []
    for i, scale in enumerate(_EN_SCALES):
        v = (n // (1000 ** i)) % 1000
        if v:
            parts.append(_en_three(v) + scale)
    return " ".join(reversed(parts))


def _en_ordinal(n: int) -> str:
    r, o = n % 100, n % 10

    def _with_head(head_num: int, last: str) -> str:
        return (_en_cardinal(head_num) + " " if head_num > 0 else "") + last

    if 0 < r < 13:
        return _with_head(n - r, _EN_ORD_SMALL.get(r, _EN_ONES[r] + "th"))
    if 13 <= r <= 19:
        return _with_head(n - r, _EN_ONES[r] + "th")
    if r % 10 == 0:
        if 20 <= r <= 90:
            return _with_head(n - r, _EN_TENS[r // 10][:-1] + "ieth")
        words = _en_cardinal(n).split()
        words[-1] += "th"
        return " ".join(words)
    return _with_head(n - o, _EN_ORD_SMALL.get(o, _EN_ONES[o] + "th"))


def _en_year(n: int) -> str:
    hi, lo = n // 100, n % 100
    if n % 1000 == 0:
        return _en_cardinal(n)
    if 2001 <= n <= 2009:
        return f"two thousand {_en_cardinal(lo)}"
    if lo == 0:
        return f"{_en_cardinal(hi)} hundred"
    if lo < 10:
        return f"{_en_cardinal(hi)} oh {_en_cardinal(lo)}"
    return f"{_en_cardinal(hi)} {_en_cardinal(lo)}"


def _en_decade(n: int) -> str:
    hi, lo = n // 100, n % 100
    if n == 2000:
        return "two thousands"
    if hi == 0:
        return _EN_TENS[lo // 10][:-1] + "ies" if lo >= 20 else _en_cardinal(n) + "s"
    if lo == 0:
        return f"{_en_cardinal(hi)} hundreds"
    if lo == 10:
        return f"{_en_cardinal(hi)} tens"
    return f"{_en_cardinal(hi)} {_EN_TENS[lo // 10][:-1]}ies"


def _en_digits(s: str) -> List[str]:
    return [_EN_ONES[int(c)] for c in s if _is_digit(c)]


def _en_time(h: int, m: int, sec: int, has_ampm: bool) -> List[str]:
    words = _en_cardinal(h).split()
    if m == 0 and sec == 0:
        if not has_ampm:
            words.append("o'clock")
    else:
        if m:
            words.extend(["oh"] + _en_cardinal(m).split() if m < 10 else _en_cardinal(m).split())
        if sec:
            words.extend(_en_cardinal(sec).split() + ["seconds"])
    return words


def _en_code_digits(d: str) -> List[str]:
    """紧跟字母的 3–4 位编码：1080p -> ten eighty，720p -> seven twenty，h264 -> two six four。"""
    if len(d) == 4 and d[0] in "12":
        return _en_cardinal(int(d[:2])).split() + _en_cardinal(int(d[2:])).split()
    if len(d) == 3:
        return _en_cardinal(int(d[:1])).split() + _en_cardinal(int(d[1:])).split()
    return _en_digits(d)


def _num_split(body: str) -> Tuple[List[str], List[str], str]:
    """数字主体 -> (数字段, 段间分隔符, 末尾悬挂分隔符)。"""
    toks = re.split(r"([.,:/~-])", body)
    groups, seps = toks[0::2], toks[1::2]
    trailing = ""
    if body and body[-1] in _EN_NUM_SEPARATORS:
        trailing = seps.pop()
        groups.pop()
    return groups, seps, trailing


def normalize_number(
    raw: str, is_zh: bool, final: bool, next_letter: str = "", zh_unit: str = "", no_liang: bool = False
) -> List[Tuple[str, object]]:
    """数字表达式 -> 朗读片段列表 [("zh", 文本) | ("en", [词, ...]) | ("punct", 符号)]。

    raw 可含：正负 / 货币前缀，数字段与 . , : / - ~ 分隔符，以及已并入的后缀（% / °c / °f / ° /
    st|nd|rd|th / am|pm / s）。final=False 为流式推测读法（末尾悬挂分隔符与未写满的千分位段先不读）；
    final=True 为定稿读法（悬挂分隔符按标点输出："2026." -> "二零二六" + "."）。
    zh_unit 是紧跟数字的中文量词（由流式前端匹配），并入同一音节串以保留跨字变调。
    next_letter 是紧跟数字的字母（"1080p" 的 "p"），用于编码 / 分辨率读法。
    """
    seg_zh: List[str] = []
    items: List[Tuple[str, object]] = []

    def flush():
        if seg_zh:
            items.append(("zh", "".join(seg_zh)) if is_zh else ("en", " ".join(seg_zh).split()))
            seg_zh.clear()

    s = raw
    sign, cur = "", ""
    while s and s[0] in _NUM_PREFIX_CHARS:
        c, s = s[0], s[1:]
        if c in _CUR_PREFIX:
            cur = _CUR_PREFIX[c]
        elif c == "-":
            sign = "neg"
        elif c == "+":
            sign = "pos"
        else:
            sign = "pm"
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    temp = ""
    if s.endswith("°c"):
        temp, s = "c", s[:-2]
    elif s.endswith("°f"):
        temp, s = "f", s[:-2]
    elif s.endswith("°"):
        temp, s = "deg", s[:-1]
    ord_sfx = ""
    m = re.search(r"\d(st|nd|rd|th)$", s)
    if m:
        ord_sfx, s = m.group(1), s[: -len(m.group(1))]
    ampm = ""
    decade = False
    if not is_zh:
        m = re.search(r"\d(am|pm)$", s)
        if m:
            ampm, s = m.group(1), s[:-2]
        elif len(s) >= 2 and s.endswith("s") and _is_digit(s[-2]):
            decade, s = True, s[:-1]

    groups, seps, trailing = _num_split(s)
    if len(groups) > 1 and groups[0] == "":
        groups[0] = "0"  # ".5" -> 0.5
    if not groups or any((not g) or not g.isdigit() for g in groups):
        flush()
        items.append(("zh", _zh_digits(s)) if is_zh else ("en", _en_digits(s)))
        return items

    liang = bool(zh_unit) and zh_unit not in _ZH_NO_LIANG_UNITS and not no_liang
    cents: Optional[str] = None
    # pieces: ("num", 中文串, [英文词]) | ("punct", 符号)
    pieces: List[Tuple[str, object, object]] = []

    def plain(d: str):
        if len(d) > 18:  # 超出 64 位范围的超长数字：逐位读
            pieces.append(("num", _zh_digits(d), _en_digits(d)))
            return
        pieces.append(("num", _zh_cardinal(int(d), liang), _en_cardinal(int(d)).split()))

    def single(d: str):
        """无分隔符的单段数字（含年份 / 电话号码 / 编码 / 序数 / 年代规则）。"""
        n = int(d) if len(d) <= 18 else 10 ** 19  # 超长：落入逐位读分支
        code_like = len(d) >= 11 or (8 <= len(d) <= 10 and n % 10 ** 6 != 0)  # 手机号 / 编码逐位读（整百万的读作数量）
        if is_zh:
            if (
                code_like
                or len(d) > 18
                or (len(d) > 1 and d[0] == "0")
                or (len(d) == 4 and zh_unit in _ZH_YEAR_UNITS)
                or (len(d) == 4 and 1900 <= n <= 2099 and not cur and not zh_unit and not pct)
                or (zh_unit in _ZH_ID_UNITS and len(d) >= 3)
                or (next_letter and (len(d) >= 4 or d[-1] != "0" or next_letter in "pi"))
            ):
                z = _zh_digits(d)
            else:
                z = _zh_cardinal(n, liang)
            pieces.append(("num", z, []))
            return
        if code_like or len(d) > 18 or (len(d) > 1 and d[0] == "0"):
            e = _en_digits(d)
        elif decade and len(d) in (2, 4):
            e = _en_decade(n).split()
        elif ord_sfx:
            e = _en_ordinal(n).split()
        elif next_letter and len(d) >= 3 and (len(d) >= 4 or d[-1] != "0" or next_letter in "pi"):
            e = _en_code_digits(d) if next_letter in "pi" else _en_digits(d)
        elif len(d) == 4 and 1000 <= n <= 2999 and not cur and not ampm and not pct:
            e = _en_year(n).split()
        else:
            e = _en_cardinal(n).split()
        pieces.append(("num", "", e))

    def conn(zh: str, en: List[str]):
        pieces.append(("num", zh, en))

    def time_read(gs: List[str]):
        h = int(gs[0])
        mi = int(gs[1]) if len(gs) > 1 else 0
        sec = int(gs[2]) if len(gs) > 2 else 0
        if is_zh:
            z = [_zh_cardinal(h), "点"]
            if mi == 0 and sec == 0:
                z.append("整")
            else:
                if mi:
                    z.append((_zh_cardinal(mi) if mi >= 10 else "零" + _ZH_DIGIT_CHARS[mi]) + "分")
                if sec:
                    z.append((_zh_cardinal(sec) if sec >= 10 else "零" + _ZH_DIGIT_CHARS[sec]) + "秒")
            pieces.append(("num", "".join(z), []))
        else:
            pieces.append(("num", "", _en_time(h, mi, sec, bool(ampm))))

    unit_consumed = False  # 日期后的 "日 / 号" 已并入读法，不再重复追加

    def date_read(gs: List[str]):
        nonlocal unit_consumed
        g = list(gs)
        year = ""
        if len(g) == 3 and len(g[2]) == 4 and len(g[0]) <= 2:
            year = g.pop()  # 美式 MM/DD/YYYY
        elif len(g) == 3 or (len(g) == 2 and len(g[0]) == 4):
            year, g = g[0], g[1:]
        if is_zh:
            z = ((_zh_digits(year) + "年") if year else "") + _zh_cardinal(int(g[0])) + "月"
            if len(g) > 1:
                z += _zh_cardinal(int(g[1])) + ("号" if zh_unit == "号" else "日")
                unit_consumed = zh_unit in ("日", "号")
            pieces.append(("num", z, []))
        else:
            e = [_EN_MONTHS[int(g[0]) - 1]]
            if len(g) > 1:
                e.extend(_en_ordinal(int(g[1])).split())
            if year:
                ny = int(year)
                e.extend((_en_year(ny) if 1000 <= ny <= 2999 else _en_cardinal(ny)).split())
            pieces.append(("num", "", e))

    def frac_read(gs: List[str]):
        a, b = int(gs[0]), int(gs[1])
        if is_zh:
            pieces.append(("num", f"{_zh_cardinal(b)}分之{_zh_cardinal(a)}", []))
            return
        if (a, b) == (1, 2):
            e = ["one", "half"]
        elif (a, b) == (1, 4):
            e = ["one", "quarter"]
        elif b in (2, 4):
            e = _en_cardinal(a).split() + ["halves" if b == 2 else "quarters"]
        else:
            e = _en_cardinal(a).split()
            ord_words = _en_ordinal(b).split()
            if len(ord_words) > 1 and ord_words[0] == "one":
                ord_words = ord_words[1:]
            ord_words[-1] += "s" if a > 1 else ""
            e.extend(ord_words)
        pieces.append(("num", "", e))

    def ratio_read(gs: List[str]):
        for i, g in enumerate(gs):
            if i:
                conn("比", ["to"])
            single(g)

    def range_read(gs: List[str]):
        for i, g in enumerate(gs):
            if i:
                conn("到", ["to"])
            single(g)

    def two_digit_ok(g: str) -> bool:
        return len(g) == 2 and int(g) <= 59

    if not seps:
        single(groups[0])
    elif all(sp == "," for sp in seps):
        complete = 1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:])
        if complete:
            plain("".join(groups))
        elif not final:
            full = groups[:-1]
            if len(full) >= 2 and all(len(g) == 3 for g in full[1:]):
                plain("".join(full))
            else:
                single(full[0])
            trailing = ""  # 流式：未写满的最后一段与逗号先不读
        else:
            for i, g in enumerate(groups):
                if i:
                    pieces.append(("punct", ","))
                single(g)
    elif seps == ["."] and len(groups) == 2:
        if cur and len(groups[1]) == 2 and not is_zh:
            cents = groups[1]
            pieces.append(("num", "", _en_cardinal(int(groups[0])).split()))
        else:
            plain(groups[0])
            conn("点", ["point"])
            pieces.append(("num", _zh_digits(groups[1]), _en_digits(groups[1])))
    elif all(sp == "." for sp in seps):  # 版本号 1.2.3
        plain(groups[0])
        for g in groups[1:]:
            conn("点", ["point"])
            pieces.append(("num", _zh_digits(g), _en_digits(g)))
    elif all(sp == ":" for sp in seps) and len(groups) in (2, 3):
        h = groups[0]
        ok = 1 <= len(h) <= 2 and int(h) <= 23 and all(two_digit_ok(g) for g in groups[1:])
        if not ok and not final and len(groups) == 2 and len(groups[1]) == 1 and int(h) <= 23:
            ok = True  # 流式：分钟数还没写完
        if ok and not (ampm and int(h) > 12):
            time_read(groups)
        elif len(groups) == 2:
            ratio_read(groups)
        else:
            for i, g in enumerate(groups):
                if i:
                    pieces.append(("punct", ":"))
                single(g)
    elif (
        not is_zh
        and not (pct or cur or temp or ampm)
        and all(sp == "-" for sp in seps)
        and [len(g) for g in groups] in ([3, 4], [3, 3, 4], [1, 3, 3, 4])
    ):
        # 美式电话号码（555-1234 / 415-555-1234 / 1-800-555-0199）：按段逐位读
        for i, g in enumerate(groups):
            if i:
                pieces.append(("punct", ","))
            pieces.append(("num", "", _en_digits(g)))
    elif all(sp == seps[0] for sp in seps) and seps[0] in "-/" and len(groups) in (2, 3):
        sp = seps[0]
        is_date = False
        if len(groups) == 3:
            g0, g1, g2 = groups
            if len(g0) == 4 and 1000 <= int(g0) <= 2999 and 1 <= int(g1) <= 12 and 1 <= int(g2) <= 31:
                is_date = True
            elif not is_zh and len(g2) == 4 and 1000 <= int(g2) <= 2999 and 1 <= int(g0) <= 12 and 1 <= int(g1) <= 31:
                is_date = True  # 美式日期 MM/DD/YYYY 或 MM-DD-YYYY
        elif not (pct or cur or temp or ampm):  # 带百分比 / 货币 / 温度的是数量，不是日期
            a, b = groups
            if len(a) == 4 and 1000 <= int(a) <= 2999 and 1 <= int(b) <= 12:
                is_date = True  # 2026-11 / 2026/11
            elif sp == "/":
                is_date = 1 <= int(a) <= 12 and 1 <= int(b) <= 31 and (int(b) > 12 or zh_unit in ("日", "号"))
            else:
                is_date = 1 <= int(a) <= 12 and 1 <= int(b) <= 31 and zh_unit in ("日", "号")  # "11-30号"
        if is_date:
            date_read(groups)
        elif sp == "/" and len(groups) == 2 and 1 <= int(groups[0]) <= 12 and (
            2 <= int(groups[1]) <= 12 or int(groups[1]) in (16, 20, 32, 64, 100, 1000)
        ):
            frac_read(groups)
        elif sp == "/":
            ratio_read(groups)
        else:
            range_read(groups)
    else:
        for i, g in enumerate(groups):
            if i and seps[i - 1] in ".,:":
                pieces.append(("punct", seps[i - 1]))
            single(g)

    if trailing and final and trailing in ".,:":
        pieces.append(("punct", trailing))

    # ---- 前后缀组装 ----
    pre_zh: List[str] = []
    pre_en: List[str] = []
    if sign:
        pre_zh.append({"neg": "负", "pos": "加", "pm": "正负"}[sign])
        pre_en.extend({"neg": ["minus"], "pos": ["plus"], "pm": ["plus or minus"]}[sign])
    if ord_sfx and is_zh:
        pre_zh.append("第")
    if pct and is_zh:
        pre_zh.append("百分之")
    num_idx = [i for i, p in enumerate(pieces) if p[0] == "num"]
    last_num = num_idx[-1] if num_idx else -1
    for i, p in enumerate(pieces):
        if p[0] == "punct":
            flush()
            items.append(("punct", p[1]))
            continue
        zh, en = p[1], list(p[2])
        if i == last_num:
            if is_zh:
                zh = zh + ("" if unit_consumed else zh_unit) + _ZH_TEMP.get(temp, "") + _ZH_CUR.get(cur, "")
            else:
                if cents is not None:
                    iv, cv = int(groups[0]), int(cents)
                    if cv == 0:
                        en += [cur + ("" if iv == 1 else "s")]
                    elif iv == 0:
                        en = _en_cardinal(cv).split() + [("cent" if cv == 1 else "cents")]
                    else:
                        en += [cur + ("" if iv == 1 else "s")] + _en_cardinal(cv).split() + [("cent" if cv == 1 else "cents")]
                elif cur:
                    iv = int(re.sub(r"\D", "", "".join(groups)) or "0")
                    en += [cur + ("" if (iv == 1 or cur == "yuan") else "s")]
                if pct:
                    en.append("percent")
                en += {"c": ["degrees", "celsius"], "f": ["degrees", "fahrenheit"], "deg": ["degrees"]}.get(temp, [])
                if ampm:
                    en.extend(list(ampm))
        seg_zh.extend(pre_zh if is_zh else pre_en)
        pre_zh = []
        pre_en = []
        seg_zh.append(zh) if is_zh else seg_zh.extend(en)
    flush()
    return items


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
        extra_p = self.lexicon_dir / "en_extra.tsv"

        has_zh = chars_p.exists() and words_p.exists()
        has_en = en_p.exists() or extra_p.exists()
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

        # 英文词典：en_words.tsv（CMUdict）之后加载人工维护的 en_extra.tsv（优先级更高）
        for p in (en_p, extra_p):
            if not p.exists():
                continue
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 2 and parts[0]:
                        phs = [f"en_{t}" for t in parts[1].split() if f"en_{t}" in self.tok2id]
                        if phs:
                            self.en_words[parts[0].lower()] = phs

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
        return _split_zh_syllable(syl)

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

    # ------------------------------------------------------------------
    # 英文
    # ------------------------------------------------------------------
    def _en_push(self, phs: List[str], arpabets: Sequence[str]):
        for p in arpabets:
            t = f"en_{p}"
            if t in self.tok2id:
                phs.append(t)

    def _en_letters_phonemes(self, s: str) -> List[str]:
        phs: List[str] = []
        for ch in s:
            if ch.isalpha():
                self._en_push(phs, _EN_LETTER_NAMES[ch.lower()].split())
        return phs

    def _en_append_s(self, phs: List[str], stressed_hiz: bool = False) -> None:
        last = phs[-1] if phs else ""
        if last in _EN_SIBILANT_PHS:
            self._en_push(phs, ["IH1", "Z"] if stressed_hiz else ["IH0", "Z"])
        elif last in _EN_VOICELESS_PHS:
            self._en_push(phs, ["S"])
        else:
            self._en_push(phs, ["Z"])

    def _en_append_ed(self, phs: List[str]) -> None:
        last = phs[-1] if phs else ""
        if last in ("en_T", "en_D"):
            self._en_push(phs, ["IH0", "D"])
        elif last in _EN_VOICELESS_PHS or last in ("en_S", "en_SH", "en_CH"):
            self._en_push(phs, ["T"])
        else:
            self._en_push(phs, ["D"])

    def _en_lookup(self, w: str, phs: List[str]) -> bool:
        """整词 / 连字符 / 所有格 / 粘着形式查词典；命中返回 True 并追加音素。"""
        ent = self.en_words.get(w)
        if ent:
            phs.extend(ent)
            return True
        if len(w) == 1 and w.isalpha() and w != "a":  # 孤立单字母按字母名（"a" 冠词由调用方按大小写区分）
            phs.extend(self._en_letters_phonemes(w))
            return True
        base = w[:-1] if (len(w) > 1 and w.endswith("'") and w[:-1] in self.en_words) else ""
        if base:
            phs.extend(self.en_words[base])
            return True
        if "'" in w and not w.startswith("'"):
            stem, cl = w.rsplit("'", 1)
            if stem and cl in _EN_CLITICS and stem in self.en_words:
                phs.extend(self.en_words[stem])
                self._en_push(phs, _EN_CLITICS[cl].split())
                return True
            if stem and cl == "s" and stem in self.en_words:
                phs.extend(self.en_words[stem])
                if stem.endswith(_EN_CLITIC_S_HIZ) or (phs and phs[-1] in _EN_SIBILANT_PHS):
                    self._en_push(phs, ["IH1", "Z"])
                else:
                    self._en_append_s(phs, stressed_hiz=True)
                return True
        if "-" in w:
            parts: List[str] = []
            for part in w.split("-"):
                if not part:
                    continue
                sub: List[str] = []
                if not self._en_lookup(part, sub):
                    if not part.isalpha():
                        return False
                    self._en_part(part, sub)
                parts.extend(sub)
            if not parts:
                return False
            phs.extend(parts)
            return True
        return False

    def _en_suffix_phonemes(self, w: str) -> Optional[List[str]]:
        """英文屈折 / 派生后缀还原（quantized / embeddings / tokenization / podcasts 等 OOV 词）。"""
        if len(w) < 4 or not w.isalpha():
            return None

        def _stem_lookup(stem: str, allow_e: bool = True, allow_dedup: bool = False, allow_y: bool = False) -> Optional[List[str]]:
            if len(stem) < 2:
                return None
            if stem in self.en_words:
                return list(self.en_words[stem])
            if allow_e and (stem + "e") in self.en_words:
                return list(self.en_words[stem + "e"])
            if allow_dedup and len(stem) >= 3 and stem[-1] == stem[-2] and stem[:-1] in self.en_words:
                return list(self.en_words[stem[:-1]])
            if allow_y and stem.endswith("i") and len(stem) >= 3 and (stem[:-1] + "y") in self.en_words:
                return list(self.en_words[stem[:-1] + "y"])
            return None

        # (suffix, arpabet_tuple_or_None_for_special, allow_e, allow_dedup, allow_y)
        suffix_rules = (
            ("ization", ("AH0", "Z", "EY1", "SH", "AH0", "N"), True, False, False),
            ("isation", ("AH0", "Z", "EY1", "SH", "AH0", "N"), True, False, False),
            ("izing", ("AY2", "Z", "IH0", "NG"), True, False, False),
            ("ising", ("AY2", "Z", "IH0", "NG"), True, False, False),
            ("ized", ("AY2", "Z", "D"), True, False, False),
            ("ised", ("AY2", "Z", "D"), True, False, False),
            ("ize", ("AY2", "Z"), True, False, False),
            ("ise", ("AY2", "Z"), True, False, False),
            ("ation", ("EY1", "SH", "AH0", "N"), True, False, False),
            ("ingly", ("IH0", "NG", "L", "IY0"), True, True, False),
            ("iness", ("IY0", "N", "AH0", "S"), False, False, False),
            ("able", ("AH0", "B", "AH0", "L"), True, True, True),
            ("ible", ("AH0", "B", "AH0", "L"), True, False, False),
            ("ment", ("M", "AH0", "N", "T"), True, False, True),
            ("ness", ("N", "AH0", "S"), True, False, True),
            ("less", ("L", "AH0", "S"), True, False, True),
            ("ful", ("F", "AH0", "L"), True, False, True),
            ("ing", ("IH0", "NG"), True, True, False),
            ("ers", ("ER0", "Z"), True, True, True),
            ("est", ("AH0", "S", "T"), True, True, True),
            ("ity", ("AH0", "T", "IY0"), True, False, False),
            ("ies", ("IY0", "Z"), False, False, False),
            ("ed", None, True, True, True),
            ("er", ("ER0",), True, True, True),
            ("ly", ("L", "IY0"), True, False, True),
            ("es", None, True, False, False),
            ("al", ("AH0", "L"), True, False, False),
            ("s", None, False, False, False),
        )
        for sfx, arpa, allow_e, allow_dedup, allow_y in suffix_rules:
            if not w.endswith(sfx):
                continue
            stem = w[: -len(sfx)]
            if len(stem) < 2:
                continue
            if sfx in ("ies", "iness"):
                base = self.en_words.get(stem + "y")
                if base:
                    out = list(base)
                    if out and out[-1] in ("en_IY0", "en_IY1", "en_IH0"):
                        out.pop()
                    self._en_push(out, arpa)
                    return out
                continue
            base = _stem_lookup(stem, allow_e=allow_e, allow_dedup=allow_dedup, allow_y=allow_y)
            if base is None:
                continue
            if sfx == "ed":
                self._en_append_ed(base)
            elif sfx in ("s", "es"):
                self._en_append_s(base, stressed_hiz=False)
            else:
                self._en_push(base, arpa)
            return base
        return None

    def _en_morph_phonemes(self, w: str) -> Optional[List[str]]:
        """词缀派生：先后缀，再前缀 + (词典/后缀)。"""
        res = self._en_suffix_phonemes(w)
        if res:
            return res
        prefixes = (
            ("pseudo", ("S", "UW1", "D", "OW0")),
            ("hyper", ("HH", "AY1", "P", "ER0")),
            ("super", ("S", "UW1", "P", "ER0")),
            ("inter", ("IH2", "N", "T", "ER0")),
            ("under", ("AH1", "N", "D", "ER0")),
            ("multi", ("M", "AH1", "L", "T", "IY0")),
            ("micro", ("M", "AY1", "K", "R", "OW2")),
            ("macro", ("M", "AE1", "K", "R", "OW2")),
            ("trans", ("T", "R", "AE1", "N", "Z")),
            ("cyber", ("S", "AY1", "B", "ER0")),
            ("auto", ("AO1", "T", "OW0")),
            ("over", ("OW1", "V", "ER0")),
            ("anti", ("AE1", "N", "T", "IY0")),
            ("semi", ("S", "EH1", "M", "IY0")),
            ("tele", ("T", "EH1", "L", "AH0")),
            ("meta", ("M", "EH1", "T", "AH0")),
            ("mono", ("M", "AA1", "N", "OW0")),
            ("pre", ("P", "R", "IY1")),
            ("non", ("N", "AA1", "N")),
            ("sub", ("S", "AH1", "B")),
            ("mis", ("M", "IH0", "S")),
            ("dis", ("D", "IH0", "S")),
            ("bio", ("B", "AY1", "OW0")),
            ("geo", ("JH", "IY1", "OW0")),
            ("tri", ("T", "R", "AY1")),
            ("un", ("AH2", "N")),
            ("re", ("R", "IY1")),
            ("de", ("D", "IY0")),
            ("co", ("K", "OW1")),
            ("bi", ("B", "AY1")),
        )
        for pfx, arpa in prefixes:
            if w.startswith(pfx) and len(w) - len(pfx) >= 3:
                rest = w[len(pfx) :]
                tail: Optional[List[str]] = None
                if rest in self.en_words:
                    tail = list(self.en_words[rest])
                else:
                    tail = self._en_suffix_phonemes(rest)
                if tail:
                    out: List[str] = []
                    self._en_push(out, arpa)
                    out.extend(tail)
                    return out
        return None

    def _en_lts_phonemes(self, w: str) -> Optional[List[str]]:
        """零依赖规则式英文 Letter-to-Sound (LTS) 兜底，用于含元音的可拼读 OOV 词（如 vocoder / spectrogram / emoji）。"""
        n = len(w)
        if n < 3 or not w.isalpha() or not any(c in "aeiou" for c in w):
            return None
        vowels = set("aeiou")
        arpa: List[str] = []
        vowel_pos: List[int] = []
        i = 0
        while i < n:
            rem = w[i:]
            # 4 字母组合
            if rem.startswith("tion"):
                arpa.extend(["SH", "AH0", "N"])
                vowel_pos.append(len(arpa) - 2)
                i += 4
                continue
            if rem.startswith("sion"):
                arpa.extend(["ZH", "AH0", "N"])
                vowel_pos.append(len(arpa) - 2)
                i += 4
                continue
            if rem.startswith("ough"):
                arpa.append("OW0")
                vowel_pos.append(len(arpa) - 1)
                i += 4
                continue
            if rem.startswith("eigh"):
                arpa.append("EY0")
                vowel_pos.append(len(arpa) - 1)
                i += 4
                continue
            if rem.startswith("augh"):
                arpa.append("AO0")
                vowel_pos.append(len(arpa) - 1)
                i += 4
                continue
            # 3 字母组合
            if rem.startswith("tch"):
                arpa.append("CH")
                i += 3
                continue
            if rem.startswith("dge"):
                arpa.append("JH")
                i += 3
                continue
            if rem.startswith("igh"):
                arpa.append("AY0")
                vowel_pos.append(len(arpa) - 1)
                i += 3
                continue
            # 2 字母辅音 / 元音 / r-控制组合
            if i + 1 < n:
                dig = w[i : i + 2]
                if dig == "ch":
                    arpa.append("CH"); i += 2; continue
                if dig == "sh":
                    arpa.append("SH"); i += 2; continue
                if dig == "th":
                    arpa.append("TH"); i += 2; continue
                if dig == "ph":
                    arpa.append("F"); i += 2; continue
                if dig == "wh":
                    arpa.append("W"); i += 2; continue
                if dig == "ng":
                    arpa.append("NG"); i += 2; continue
                if dig == "ck":
                    arpa.append("K"); i += 2; continue
                if dig == "qu":
                    arpa.extend(["K", "W"]); i += 2; continue
                if i == 0 and dig in ("kn", "gn"):
                    arpa.append("N"); i += 2; continue
                if i == 0 and dig == "wr":
                    arpa.append("R"); i += 2; continue
                if dig == "gh":
                    if i == 0:
                        arpa.append("G")
                    i += 2; continue
                if dig in ("ee", "ea", "ie"):
                    arpa.append("IY0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig in ("oo", "ew", "eu", "uu"):
                    arpa.append("UW0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig == "ou":
                    arpa.append("AW0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig == "ow":
                    arpa.append("OW0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig in ("ai", "ay", "ei"):
                    arpa.append("EY0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig == "ey":
                    arpa.append("IY0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig in ("oi", "oy"):
                    arpa.append("OY0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig in ("au", "aw"):
                    arpa.append("AO0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig == "oa":
                    arpa.append("OW0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig == "ar" and (i + 2 >= n or w[i + 2] not in vowels):
                    arpa.extend(["AA0", "R"]); vowel_pos.append(len(arpa) - 2); i += 2; continue
                if dig in ("er", "ir", "ur") and (i + 2 >= n or w[i + 2] not in vowels):
                    arpa.append("ER0"); vowel_pos.append(len(arpa) - 1); i += 2; continue
                if dig == "or" and (i + 2 >= n or w[i + 2] not in vowels):
                    arpa.extend(["AO0", "R"]); vowel_pos.append(len(arpa) - 2); i += 2; continue
                if dig[0] == dig[1] and dig[0] not in vowels:
                    if dig == "cc" and i + 2 < n and w[i + 2] in "eiy":
                        arpa.extend(["K", "S"]); i += 2; continue
                    # 跳过重复辅音的第一个，交由下一个单字母产出一次
                    i += 1; continue
            ch = w[i]
            nxt = w[i + 1] if i + 1 < n else ""
            # 词尾静音 e：拉长前一个短元音
            if ch == "e" and i == n - 1 and vowel_pos:
                vp = vowel_pos[-1]
                if len(arpa) - 1 - vp == 1:
                    long_map = {"AE0": "EY0", "EH0": "IY0", "IH0": "AY0", "AA0": "OW0", "AH0": "UW0"}
                    if arpa[vp] in long_map:
                        arpa[vp] = long_map[arpa[vp]]
                i += 1
                continue
            if ch in vowels:
                open_syl = (i + 2 < n and nxt not in vowels and w[i + 2] in vowels) or (i == n - 1)
                if ch == "a":
                    arpa.append("EY0" if open_syl and i < n - 1 else ("AH0" if i == n - 1 else "AE0"))
                elif ch == "e":
                    arpa.append("IY0" if open_syl else "EH0")
                elif ch == "i":
                    arpa.append("IY0" if i == n - 1 else ("AY0" if open_syl and i == 0 else "IH0"))
                elif ch == "o":
                    arpa.append("OW0" if open_syl else "AA0")
                else:  # u
                    arpa.append("UW0" if open_syl else "AH0")
                vowel_pos.append(len(arpa) - 1)
            elif ch == "y":
                if i == 0:
                    arpa.append("Y")
                elif i == n - 1:
                    arpa.append("IY0"); vowel_pos.append(len(arpa) - 1)
                else:
                    arpa.append("IH0"); vowel_pos.append(len(arpa) - 1)
            elif ch == "c":
                arpa.append("S" if nxt in "eiy" else "K")
            elif ch == "g":
                arpa.append("JH" if nxt in "eiy" else "G")
            elif ch == "x":
                if i == 0:
                    arpa.append("Z")
                else:
                    arpa.extend(["K", "S"])
            else:
                cmap = {
                    "b": "B", "d": "D", "f": "F", "h": "HH", "j": "JH", "k": "K", "l": "L",
                    "m": "M", "n": "N", "p": "P", "q": "K", "r": "R", "s": "S", "t": "T",
                    "v": "V", "w": "W", "z": "Z",
                }
                if ch in cmap:
                    arpa.append(cmap[ch])
            i += 1

        if not arpa or not vowel_pos:
            return None
        # 为第一个元音赋予主重音（0 -> 1）
        first_v = vowel_pos[0]
        if arpa[first_v].endswith("0"):
            arpa[first_v] = arpa[first_v][:-1] + "1"
        out: List[str] = []
        self._en_push(out, arpa)
        return out if out else None

    def _en_part(self, part: str, phs: List[str]) -> None:
        """复合词 / 驼峰切分出的一段：词典 -> 词缀 -> 复合切分 -> LTS -> 字母名。"""
        if not part:
            return
        if self._en_lookup(part, phs):
            return
        morph = self._en_morph_phonemes(part)
        if morph:
            phs.extend(morph)
            return
        sub = self._en_compound_split(part)
        if sub:
            for p in sub:
                if not self._en_lookup(p, phs):
                    phs.extend(self._en_letters_phonemes(p))
            return
        lts = self._en_lts_phonemes(part)
        if lts:
            phs.extend(lts)
            return
        phs.extend(self._en_letters_phonemes(part))

    def _en_compound_split(self, w: str) -> Optional[List[str]]:
        """OOV 小写词按词典词切成 2 段（仅当两段都在词典内且各 >=3 字母，杜绝切出残片拼字母）。"""
        n = len(w)
        if n < 6 or not w.isalpha():
            return None
        best: Optional[List[str]] = None
        for k in range(3, n - 2):
            a, b = w[:k], w[k:]
            if a in self.en_words and b in self.en_words:
                if best is None or k > len(best[0]):
                    best = [a, b]
        return best

    def _en_dotted_phonemes(self, raw: str) -> List[str]:
        """带句点的词：缩写展开（mr. -> mister）或首字母逐读（u.s. -> U S，Ph.D. -> P H D）。"""
        w = raw.lower()
        core = w.rstrip(".")
        exp = _EN_ABBREV.get(core)
        phs: List[str] = []
        if exp:
            if exp in _EN_ABBREV_SINGLE:
                return self._en_letters_phonemes(exp)
            for i, word in enumerate(exp.split()):
                if i:
                    phs.append(" ")
                phs.extend(self.en_word_phonemes(word))
            return phs
        segs_raw = raw.rstrip(".").split(".")
        segs = [x.lower() for x in segs_raw]
        if all(x.isalpha() and (len(x) == 1 or (x in _EN_INITIALISM_PARTS and segs_raw[i][:1].isupper())) for i, x in enumerate(segs)):
            return self._en_letters_phonemes("".join(segs))
        for i, s in enumerate(segs):
            if i:
                phs.append(" ")
            self._en_part(s, phs)
        return phs

    def en_word_phonemes(self, raw: str, spell: bool = False) -> List[str]:
        """英文词 -> 音素名列表（"en_..."），词与词之间用 " " 标记新的韵律词起点。"""
        phs: List[str] = []
        if not raw:
            return phs
        w = raw.lower()
        if "." in w:
            return self._en_dotted_phonemes(raw)
        if spell and w in ("a", "am", "pm"):
            return self._en_letters_phonemes(w)
        if w == "a" and raw == "A":
            return self._en_letters_phonemes("a")
        all_caps = raw.isupper() and any(c.isalpha() for c in raw)
        if all_caps and len(w) <= 3 and w in _EN_CAPS_COMMON_WORDS:
            return self._en_letters_phonemes(w)
        # 全大写缩略词复数：CPUs / GPUs / APIs / LLMs / PDFs / IDs
        if len(raw) >= 3 and raw[-1] == "s" and raw[:-1].isalpha() and raw[:-1].isupper():
            stem_phs = self.en_word_phonemes(raw[:-1])
            if stem_phs:
                self._en_append_s(stem_phs, stressed_hiz=False)
                return stem_phs
        if self._en_lookup(w, phs):
            return phs
        if all_caps and len(w) <= 5:
            return self._en_letters_phonemes(w)
        if any(c.isupper() for c in raw[1:]):
            parts = _split_camel(raw)
            merged: List[str] = []
            for p in parts:
                if merged and (len(merged[-1]) <= 2 or p.lower() not in self.en_words) and (merged[-1] + p).lower() in self.en_words:
                    merged[-1] += p
                else:
                    merged.append(p)
            for i, p in enumerate(merged):
                if i:
                    phs.append(" ")
                if p.isupper() and len(p) <= 5 and p.lower() not in self.en_words:
                    phs.extend(self._en_letters_phonemes(p))
                elif p.isupper() and len(p) <= 3 and p.lower() in _EN_CAPS_COMMON_WORDS:
                    phs.extend(self._en_letters_phonemes(p))
                else:
                    self._en_part(p.lower(), phs)
            return phs
        morph = self._en_morph_phonemes(w)
        if morph:
            return morph
        parts = self._en_compound_split(w)
        if parts:
            for i, p in enumerate(parts):
                if i:
                    phs.append(" ")
                self._en_part(p, phs)
            return phs
        lts = self._en_lts_phonemes(w)
        if lts:
            return lts
        return self._en_letters_phonemes(w)

    def en_word_to_tokens(
        self, word: str, first_bound: int = 4, final: bool = False, trailing_period: bool = False, spell: bool = False
    ) -> List[Tuple[int, int, int]]:
        phs = self.en_word_phonemes(word, spell=spell)
        toks: List[Tuple[int, int, int]] = []
        b = first_bound
        for ph in phs:
            if ph == " ":
                b = 2
                continue
            toks.append((self.tok2id.get(ph, self.unk_id), 2, b))
            b = 0
        if trailing_period:
            pid = self.tok2id.get(".", self.unk_id)
            if pid != self.unk_id:
                toks.append((pid, 0, 0))
        return toks

    # ------------------------------------------------------------------
    # 数字 / TN
    # ------------------------------------------------------------------
    def number_tokens(
        self, raw: str, is_zh: bool, final: bool = False, next_letter: str = "", zh_unit: str = "",
        no_liang: bool = False, first_bound: int = 4,
    ) -> List[Tuple[int, int, int]]:
        toks: List[Tuple[int, int, int]] = []
        b = first_bound
        for kind, val in normalize_number(raw, is_zh, final, next_letter, zh_unit, no_liang):
            if kind == "zh":
                for u in self.zh_span_to_units(val, first_bound=b):
                    toks.extend(u.tokens)
            elif kind == "en":
                for i, w in enumerate(val):
                    toks.extend(self.en_word_to_tokens(w, first_bound=(b if i == 0 else 2), spell=(w == "a")))
            else:
                pid = self.tok2id.get(val, self.unk_id)
                if pid != self.unk_id:
                    toks.append((pid, 0, 0))
                b = 4
                continue
            b = 2
        return toks

    def normalize_number_text(self, raw: str, is_zh: bool, final: bool = True, zh_unit: str = "") -> str:
        """调试 / 测试用：返回数字表达式的朗读文本。"""
        return " ".join(v if k == "zh" else " ".join(v) if k == "en" else v for k, v in normalize_number(raw, is_zh, final, False, zh_unit))

    def normalize_zh_number(self, num_str: str, is_percent: bool = False) -> str:
        return self.normalize_number_text(("%" if is_percent else "") + num_str, True)

    def normalize_en_number(self, num_str: str, is_percent: bool = False) -> str:
        return self.normalize_number_text(("%" if is_percent else "") + num_str, False)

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


def _split_camel(raw: str) -> List[str]:
    """按大小写边界切分：ChatGPT -> [Chat, GPT]；HTTPServer -> [HTTP, Server]；iPhone -> [i, Phone]。"""
    parts, cur = [], raw[0]
    for i in range(1, len(raw)):
        c = raw[i]
        if c.isupper() and (not raw[i - 1].isupper() or (i + 1 < len(raw) and raw[i + 1].islower())):
            parts.append(cur)
            cur = c
        else:
            cur += c
    parts.append(cur)
    return parts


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
        self.num_prefix = ""  # 数字前挂起的符号（- + ± ￥ $ € £），下一个字符不是数字则丢弃

        self.active_mode = None  # None | "zh" | "en" | "num"
        self.zh_first_bound = 4
        self.zh_chars: List[str] = []
        self.zh_units: List[_EmittedUnit] = []

        self.en_first_bound = 4
        self.en_word = ""
        self.en_ph_start = 0
        self.en_emitted: List[Tuple[int, int, int]] = []
        self.en_spell = False
        self.en_dot_space = False  # 带句点的缩写之后已经跨过空格
        self.en_cap_a_space = False  # 句首单字母 "A" 之后已跨过空格，等待下一个词首判断冠词/字母名
        self.en_clause_words = 0  # 当前英文子句中距上次停顿 / 短语界的词数（用于流式 boundary_id=3）

        self.num_first_bound = 4
        self.num_is_zh = True
        self.num_no_liang = False
        self.num_raw = ""  # 数字表达式原文（前缀 + 数字/分隔符 + 已并入后缀）
        self.num_tail = ""  # 正试探的尾部字符（英文后缀前缀或中文量词前缀）
        self.num_ph_start = 0
        self.num_emitted: List[Tuple[int, int, int]] = []
        self.prev_was_number = False

        self.speculative_emits = 0
        self.patches_emitted = 0
        self.patches_clipped = 0

    # ---- 发射 / 补丁 ----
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

    def _emit_tail_reconcile(self, base_global_idx, old_tail, new_tail, updates):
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

    # ---- 中文 ----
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

    # ---- 英文 ----
    def _reconcile_en(
        self, committed_count: int, updates: list, final: bool = False, next_is_break: bool = False, next_char: str = ""
    ) -> bool:
        if not self.en_word:
            return False
        word = self.en_word
        dotted = word.endswith(".")
        core = word.rstrip(".").lower()
        plain_word = False
        if final and dotted and core in _EN_ABBREV_NEEDS_NUMBER and not _is_digit(next_char):
            word = word.rstrip(".")  # "no." 后面不是数字：按普通词处理，句点单独输出
            plain_word = True
        elif final and dotted and core == "st" and bool(next_char) and next_char.isupper():
            word = "saint"  # "St. Louis" / "St. Paul" -> saint；"Main St." -> street
            dotted = False
        elif final and word == "A" and self.en_cap_a_space and bool(next_char) and next_char.islower():
            word = "a"  # 句首 "A cat..." 读冠词 AH0；"Plan A" / "A B C" 读字母 EY1
        # 首字母缩写（J. K. Rowling）后面直接跟大写词时，句点属于缩写而非句末
        initial_like = dotted and not plain_word and len(core) == 1 and bool(next_char) and next_char.isupper()
        trailing = final and next_is_break and dotted and (plain_word or (core not in _EN_ABBREV and not initial_like))
        promoted_phrase = (self.en_first_bound == 2 and self.en_clause_words >= 4 and core in _EN_PHRASE_BREAK_WORDS)
        eff_bound = 3 if promoted_phrase else self.en_first_bound
        new_toks = self.fe.en_word_to_tokens(
            word, first_bound=eff_bound, final=final, trailing_period=trailing, spell=self.en_spell
        )
        if not self.en_emitted:
            self.en_ph_start = self.total_emitted
            self._emit_append(new_toks, updates)
            self.en_emitted = new_toks
            self.speculative_emits += 1
            return promoted_phrase
        if self.en_ph_start < committed_count:
            if new_toks != self.en_emitted:
                self.patches_clipped += 1
            return promoted_phrase
        self._emit_tail_reconcile(self.en_ph_start, self.en_emitted, new_toks, updates)
        self.en_emitted = new_toks
        return promoted_phrase

    def _en_can_take_dot(self) -> bool:
        """当前英文词能否把紧随的 '.' 并入（缩写 mr./st./ms. 或首字母缩写 u.s./J./Ph.D.）。"""
        w = self.en_word.lower()
        if not w:
            return False
        if "." not in w:
            if len(w) == 1 and w.isalpha():
                return True
            if w in _EN_INITIALISM_PARTS and self.en_word[:1].isupper():
                return True
            return w in _EN_ABBREV and w not in _EN_ABBREV_DOTTED
        if w.endswith("."):
            return False
        last = w.rsplit(".", 1)[-1]
        return (len(last) == 1 and last.isalpha()) or last in _EN_ABBREV \
            or (last in _EN_INITIALISM_PARTS and self.en_word.rsplit(".", 1)[-1][:1].isupper())

    # ---- 数字 ----
    def _num_unit(self) -> str:
        return self.num_tail if (self.num_is_zh and self.num_tail in _ZH_NUM_UNIT_SET) else ""

    def _num_digit_body(self) -> str:
        return re.sub(r"[^\d]", "", self.num_raw)

    def _num_suffix_ok(self, cand: str) -> Tuple[bool, bool]:
        """字母后缀试探：返回 (是否合法前缀, 是否已是完整后缀)。"""
        raw = self.num_raw
        if raw.endswith("°"):
            return cand in ("c", "f"), cand in ("c", "f")
        if not raw or not _is_digit(raw[-1]):
            return False, False
        if cand in ("n", "nd", "r", "rd", "t", "th"):
            return True, cand in ("nd", "rd", "th")
        if cand in ("s", "st"):
            return True, cand == "st"  # "s" 可能是 "st" 的前缀，留到定稿再按年代处理
        if not self.num_is_zh and cand in ("a", "am", "p", "pm"):
            digits = self._num_digit_body()
            ok = (":" in raw) or (raw == digits and len(digits) <= 2 and int(digits) <= 12)
            return ok, ok and cand in ("am", "pm")
        return False, False

    def _reconcile_number(
        self, committed_count: int, updates: list, final: bool = False, next_letter: str = "", unit: Optional[str] = None
    ):
        if not self.num_raw or not final:
            return  # 数字在结束前不发射：推测读法一旦被提交就无法再修正（手机号 / 日期等）
        if unit is None:
            unit = self._num_unit()
        new_toks = self.fe.number_tokens(
            self.num_raw, self.num_is_zh, final=final, next_letter=next_letter, zh_unit=unit,
            no_liang=self.num_no_liang, first_bound=self.num_first_bound,
        )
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

    def _num_can_merge_decade_s(self) -> bool:
        return (
            self.num_tail.lower() == "s"
            and not self.num_is_zh
            and bool(self.num_raw)
            and _is_digit(self.num_raw[-1])
            and len(self._num_digit_body()) in (2, 4)
        )

    def _num_finalize(self, committed_count: int, updates: list, next_letter: str = ""):
        unit = self._num_unit()
        if self._num_can_merge_decade_s() and not next_letter:
            self.num_raw += "s"  # 90s / 1990s：年代后缀在数字结束时并入
            self.num_tail = ""
        if self.num_raw:
            self._reconcile_number(committed_count, updates, final=True, next_letter=next_letter, unit=unit)
        self.num_raw = ""
        self.num_tail = ""
        self.num_emitted = []
        self.pending_bound = 2
        self.active_mode = None
        self.prev_was_number = True

    def _num_body_open(self) -> bool:
        """数字主体末尾是否为数字（可接 % / 温度 / 字母后缀 / 分隔符）。"""
        return bool(self.num_raw) and _is_digit(self.num_raw[-1])

    def _num_can_extend(self) -> bool:
        """是否还能接数字（末尾是数字，或 "3." / "12:" 这样悬挂着的分隔符）。"""
        return bool(self.num_raw) and (_is_digit(self.num_raw[-1]) or self.num_raw[-1] in _EN_NUM_SEPARATORS)

    def _num_feed(self, ch: str, committed_count: int, updates: list, work: list):
        """数字模式下处理一个字符；需要结束数字时把当前字符（及试探失败的尾部）塞回 work 重新处理。"""
        if _is_digit(ch):
            if self.num_tail or not self._num_can_extend():
                tail, self.num_tail = self.num_tail, ""
                self._num_finalize(committed_count, updates)
                work[:0] = list(tail) + [ch]
                return
            self.num_raw += ch
            self._reconcile_number(committed_count, updates)
            return
        if ch in _EN_NUM_SEPARATORS:
            if self._num_can_merge_decade_s():
                self._num_finalize(committed_count, updates)
                work[:0] = [ch]
                return
            if self.num_tail or not self._num_body_open():
                tail, self.num_tail = self.num_tail, ""
                self._num_finalize(committed_count, updates)
                work[:0] = list(tail) + [ch]
                return
            self.num_raw += ch
            self._reconcile_number(committed_count, updates)
            return
        if ch == "%":
            if self.num_tail or not self._num_body_open():
                tail, self.num_tail = self.num_tail, ""
                self._num_finalize(committed_count, updates)
                work[:0] = list(tail) + [ch]
                return
            self.num_raw += "%"
            self._reconcile_number(committed_count, updates)
            self._num_finalize(committed_count, updates)
            return
        if ch in _TEMP_SUFFIX:
            if self.num_tail or not self._num_body_open():
                tail, self.num_tail = self.num_tail, ""
                self._num_finalize(committed_count, updates)
                work[:0] = list(tail) + [ch]
                return
            self.num_raw += _TEMP_SUFFIX[ch]
            self._reconcile_number(committed_count, updates)
            if ch != "°":
                self._num_finalize(committed_count, updates)
            return
        if _is_alpha(ch):
            ok, complete = self._num_suffix_ok((self.num_tail + ch).lower())
            if ok:
                self.num_tail += ch
                if complete:
                    self.num_raw += self.num_tail.lower()
                    self.num_tail = ""
                self._reconcile_number(committed_count, updates)
                return
            tail, self.num_tail = self.num_tail, ""
            self._num_finalize(committed_count, updates, next_letter=ch.lower())
            work[:0] = list(tail) + [ch]
            return
        if _is_cjk(ch) and self.num_is_zh:
            cand = self.num_tail + ch
            if cand in _ZH_UNIT_PREFIXES:
                self.num_tail = cand
                self._reconcile_number(committed_count, updates)
                return
            tail, self.num_tail = self.num_tail, ""
            self._num_finalize(committed_count, updates)
            work[:0] = (list(tail) if tail not in _ZH_NUM_UNIT_SET else []) + [ch]
            return
        if self._num_can_merge_decade_s():
            self._num_finalize(committed_count, updates)
            work[:0] = [ch]
            return
        tail, self.num_tail = self.num_tail, ""
        self._num_finalize(committed_count, updates)
        work[:0] = list(tail) + [ch]

    # ---- 状态切换 ----
    def _finalize_active(self, committed_count: int, updates: list, next_is_break: bool = False, next_char: str = ""):
        if self.active_mode == "zh":
            self.zh_chars.clear()
            self.zh_units.clear()
            self.pending_bound = 2
            self.en_clause_words = 0
        elif self.active_mode == "en":
            promoted = self._reconcile_en(committed_count, updates, final=True, next_is_break=next_is_break, next_char=next_char)
            self.en_clause_words = 1 if promoted else (self.en_clause_words + 1)
            self.en_word = ""
            self.en_emitted = []
            self.en_dot_space = False
            self.en_cap_a_space = False
            self.pending_bound = 2
        elif self.active_mode == "num":
            self._num_finalize(committed_count, updates)
        self.active_mode = None

    def _start_en(self, ch: str, committed_count: int, updates: list):
        self._finalize_active(committed_count, updates, next_is_break=ch in "'.-")
        self.active_mode = "en"
        self.en_first_bound = self.pending_bound
        self.en_word = ""
        self.en_emitted = []
        self.en_dot_space = False
        self.en_cap_a_space = False
        self.en_spell = self.prev_was_number  # 紧跟数字的 am / pm 按字母读

    def _process(self, ch: str, nxt: str, committed_count: int, updates: list, work: list):
        if self.num_prefix and not _is_digit(ch) and ch not in _NUM_PREFIX_CHARS:
            self.num_prefix = ""

        # 标贝韵律标记 #1..#4
        if self.pending_hash:
            self.pending_hash = False
            if ch in "1234":
                self._finalize_active(committed_count, updates)
                if ch != "4":
                    self.pending_bound = max(self.pending_bound, 2 + (ord(ch) - ord("1")))
                return
        if ch == "#":
            self.pending_hash = True
            return

        if self.active_mode == "num":
            self._num_feed(ch, committed_count, updates, work)
            return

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
            self.prev_was_number = False
            if not _is_cjk(nxt):
                self._reconcile_zh(committed_count, updates)
            return

        if _is_digit(ch):
            prev_cjk = self.zh_chars[-1] if (self.active_mode == "zh" and self.zh_chars) else ""
            self._finalize_active(committed_count, updates, next_char=ch)
            self.active_mode = "num"
            self.num_first_bound = self.pending_bound
            lang = self.default_lang
            if lang == "zh":
                self.num_is_zh = True
            elif lang == "en":
                self.num_is_zh = False
            else:
                self.num_is_zh = self.seen_zh or (not self.seen_en)
            self.num_no_liang = prev_cjk in ("第", "初")
            self.num_raw = self.num_prefix + ch
            self.num_prefix = ""
            self.num_tail = ""
            self.num_emitted = []
            self._reconcile_number(committed_count, updates)
            return

        if ch in _NUM_PREFIX_CHARS and not (self.active_mode == "en" and ch == "-"):
            self._finalize_active(committed_count, updates)
            if len(self.num_prefix) < 2:
                self.num_prefix += ch
            return

        if _is_alpha(ch) or (self.active_mode == "en" and ch in ("'", "-")) \
                or (self.active_mode == "en" and ch == "." and self._en_can_take_dot()):
            self.seen_en = True
            if self.active_mode != "en":
                self._start_en(ch, committed_count, updates)
            elif self.en_cap_a_space:
                self._finalize_active(committed_count, updates, next_is_break=True, next_char=ch)
                self._start_en(ch, committed_count, updates)
            elif self.en_dot_space or ("." in self.en_word and self.en_word.endswith(".")):
                # 已完成的缩写（mr.）或跨过空格的首字母缩写（J. K.）后跟字母：结束缩写，另起一个词
                # 注意 U.S.A. 中 "U.S." 未跨空格且属于单字母点串，不应提前截断
                core = self.en_word.rstrip(".").lower()
                is_multi_dot_initial = (not self.en_dot_space) and ("." in core) and (len(core.rsplit(".", 1)[-1]) == 1)
                if self.en_dot_space or (core in _EN_ABBREV and not is_multi_dot_initial):
                    self._finalize_active(
                        committed_count, updates, next_is_break=self.en_dot_space, next_char=ch
                    )
                    self._start_en(ch, committed_count, updates)
            self.en_word += ch
            self.prev_was_number = False
            # 只有已经看到词的结束符才发射；分块边界（nxt 为空）以及待上下文消歧的带点缩写 / 句首 "A" 不提前推测
            word_cont = _is_alpha(nxt) or nxt in ("'", "-") or (nxt == "." and self._en_can_take_dot())
            defer_ctx = self.en_word.endswith(".") or (self.en_word == "A" and self.en_first_bound == 4)
            if nxt and not word_cont and not defer_ctx:
                self._reconcile_en(committed_count, updates)
            return

        if ch in _PUNC_SET:
            self._finalize_active(committed_count, updates, next_is_break=True, next_char=ch)
            pid = self.fe.tok2id.get(ch, self.fe.unk_id)
            if pid != self.fe.unk_id:
                self._emit_append([(pid, 0, 0)], updates)
            self.pending_bound = 4
            self.en_clause_words = 0
            self.prev_was_number = False
            return

        if self.active_mode == "en":
            if ch == " " and "." in self.en_word:
                self.en_dot_space = True  # "no. 5" / "J. K. Rowling" / "St. Louis"：等下一个非空格字符再定稿
                return
            if ch == " " and self.en_word == "A" and self.en_first_bound == 4:
                self.en_cap_a_space = True  # 句首 "A"：等下一个非空格字符区分 "A cat" 与 "A B C"
                return
            # 只用当前字符做判断（不能用 nxt），保证逐字 / 整句结果一致
            self._finalize_active(committed_count, updates, next_is_break=True, next_char=ch)
        elif self.active_mode == "zh" and self.zh_chars:
            self._reconcile_zh(committed_count, updates)

    def push_text(self, chunk: str, committed_count: int = 0) -> list:
        updates: list = []
        if self.finished or not chunk:
            return updates
        self._ensure_bos(updates)

        n = len(chunk)
        for i, raw_ch in enumerate(chunk):
            work = [raw_ch]
            while work:
                ch = _normalize_char(work.pop(0))
                nxt_raw = work[0] if work else (chunk[i + 1] if i + 1 < n else "")
                nxt = _normalize_char(nxt_raw) if nxt_raw else ""
                self._process(ch, nxt, committed_count, updates, work)
        return updates

    def finish(self, committed_count: int = 0) -> list:
        updates: list = []
        if self.finished:
            return updates
        self._ensure_bos(updates)
        self.num_prefix = ""
        if self.active_mode == "zh" and self.zh_chars:
            self._reconcile_zh(committed_count, updates)
        elif self.active_mode == "en":
            self._reconcile_en(committed_count, updates, final=True, next_is_break=True, next_char="")
        elif self.active_mode == "num":
            self._num_finalize(committed_count, updates)
        self._finalize_active(committed_count, updates, next_is_break=True)
        self._emit_append([(self.fe.eos_id, 0, 0)], updates)
        self.finished = True
        return updates
