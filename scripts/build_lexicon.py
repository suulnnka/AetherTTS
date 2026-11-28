#!/usr/bin/env python3
"""
离线词典编译脚本（类似 sherpa-onnx 的 lexicon 生成流程）。

仅在构建词典资产时使用 pypinyin / jieba / cmudict，生成纯文本 TSV 静态词典文件，
供 C++17 核心引擎 (libaethertts_c_api) 与纯标准库 Python 前端 (scripts/lexicon_frontend.py)
在推理期零依赖直接加载（推理期彻底移除 jieba / pypinyin / g2p_en / nltk）。

输出目录（默认 ./onnx_export/lexicon/）：
  - zh_chars.tsv : char<TAB>freq<TAB>pinyin_tone3        （覆盖 20,901+ 常用汉字，0 <unk>）
  - zh_words.tsv : word<TAB>freq[<TAB>py1 py2 ...]       （融合 pypinyin 全量多音词表 + jieba 高频词频，同默认读音时省略第 3 列）
  - en_words.tsv : word<TAB>ARPABET1 ARPABET2 ...        （来自 CMUdict，全部校验在模型词表内）
"""
import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.text_frontend import BilingualPhonemeFrontend

_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_EN_WORD_RE = re.compile(r"^[a-z][a-z'\-]*$")


def _normalize_tone3(py: str) -> str:
    py = py.strip().lower().replace("ü", "v").replace("u:", "v").replace("ê", "e")
    if not py:
        return ""
    if py[-1] not in "12345":
        py += "5"
    return py


def build_zh_lexicon(out_dir: Path, fe: BilingualPhonemeFrontend, min_jieba_freq: int = 30):
    from pypinyin import Style, pinyin
    from pypinyin.contrib.tone_convert import to_tone3
    from pypinyin.phrases_dict import phrases_dict
    from pypinyin.pinyin_dict import pinyin_dict
    import jieba

    # 1. 读取 jieba 词频（含单字频，用于纯 C++/Python DAG 动态规划分词）
    jieba_freq = {}
    with open(jieba.get_dict_file().name, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            w = parts[0]
            if not _CJK_RE.match(w):
                continue
            try:
                fr = int(parts[1])
            except ValueError:
                continue
            if fr > jieba_freq.get(w, 0):
                jieba_freq[w] = fr

    # 2. 单字表：覆盖全部 U+4E00..U+9FFF 中可发音字符 + pinyin_dict 内 CJK 字符
    char_py = {}
    for cp in range(0x4E00, 0x9FFF + 1):
        ch = chr(cp)
        res = pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
        py = _normalize_tone3(res[0][0]) if (res and res[0]) else ""
        if not py:
            raw = pinyin_dict.get(cp, "")
            if raw:
                py = _normalize_tone3(to_tone3(raw.split(",")[0], neutral_tone_with_five=True))
        if not py:
            continue
        phs = fe._split_zh_syllable(py)
        if phs and all(p in fe.tok2id for p in phs):
            char_py[ch] = py

    zh_chars_path = out_dir / "zh_chars.tsv"
    with open(zh_chars_path, "w", encoding="utf-8", newline="\n") as f:
        for ch in sorted(char_py.keys()):
            fr = max(jieba_freq.get(ch, 1), 1)
            f.write(f"{ch}\t{fr}\t{char_py[ch]}\n")

    # 3. 词表：全量 pypinyin phrases_dict + jieba 高频多字词（长度 2..6）
    # 对每个 jieba 复合词（如「中国银行」「工商银行」「音乐厅」）也在离线阶段用 pypinyin
    # 计算真实词级读音；只要与逐字默认读音不同就写入第 3 列覆盖，彻底解决复合词漏多音字问题！
    words = {}  # word -> (freq, optional_override_pinyin_list)
    for w, fr in jieba_freq.items():
        if 2 <= len(w) <= 6 and fr >= min_jieba_freq:
            if not all(c in char_py for c in w):
                continue
            res = pinyin(w, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
            override = None
            if len(res) == len(w):
                pys = [_normalize_tone3(x[0]) for x in res if x]
                if len(pys) == len(w) and all(
                    (phs := fe._split_zh_syllable(p)) and all(t in fe.tok2id for t in phs)
                    for p in pys
                ):
                    default_pys = [char_py[c] for c in w]
                    if pys != default_pys:
                        override = pys
            words[w] = (fr, override)

    for w, py_lists in phrases_dict.items():
        if not (2 <= len(w) <= 8) or not _CJK_RE.match(w):
            continue
        if len(py_lists) != len(w):
            continue
        pys = []
        valid = True
        for item in py_lists:
            if not item:
                valid = False
                break
            py = _normalize_tone3(to_tone3(item[0], neutral_tone_with_five=True))
            phs = fe._split_zh_syllable(py)
            if not phs or any(p not in fe.tok2id for p in phs):
                valid = False
                break
            pys.append(py)
        if not valid:
            continue
        # 仅当与单字默认读音不同，才显式保存第 3 列，压缩文件体积
        default_pys = [char_py.get(c, "") for c in w]
        override = pys if pys != default_pys else None
        # 若该多音词未在 jieba 中出现或频次偏低，给一个合理的默认词频（高于单字乘积），保证分词能匹配到它
        fr = jieba_freq.get(w, 0)
        if fr == 0:
            fr = max(min_jieba_freq, 50)
        words[w] = (fr, override)

    # 补充常用口语/多音/混读高频词，防止低频被拆开
    extra_phrases = {
        "银行": (50000, ["yin2", "hang2"]),
        "行长": (20000, ["hang2", "zhang3"]),
        "行走": (20000, ["xing2", "zou3"]),
        "行业": (50000, ["hang2", "ye4"]),
        "便宜": (40000, ["pian2", "yi5"]),
        "音乐": (60000, ["yin1", "yue4"]),
        "快乐": (60000, ["kuai4", "le4"]),
        "重要": (80000, ["zhong4", "yao4"]),
        "重复": (30000, ["chong2", "fu4"]),
        "长短": (15000, ["chang2", "duan3"]),
        "成长": (50000, ["cheng2", "zhang3"]),
        "一会儿": (30000, ["yi1", "hui4", "er5"]),
    }
    for w, (fr, pys) in extra_phrases.items():
        old_fr = words[w][0] if w in words else 0
        words[w] = (max(old_fr, fr), pys)

    zh_words_path = out_dir / "zh_words.tsv"
    with open(zh_words_path, "w", encoding="utf-8", newline="\n") as f:
        for w in sorted(words.keys()):
            fr, override = words[w]
            if override is not None:
                f.write(f"{w}\t{fr}\t{' '.join(override)}\n")
            else:
                f.write(f"{w}\t{fr}\n")

    n_override = sum(1 for _, ov in words.values() if ov is not None)
    return len(char_py), len(words), n_override


def build_en_lexicon(out_dir: Path, fe: BilingualPhonemeFrontend):
    en_entries = {}
    try:
        import cmudict

        cmu = cmudict.dict()
        for word, prons in cmu.items():
            w = word.strip().lower()
            if not _EN_WORD_RE.match(w) or not prons:
                continue
            phs = [p for p in prons[0] if f"en_{p}" in fe.tok2id]
            if phs:
                en_entries[w] = phs
    except ImportError:
        print("[Warn] cmudict 未安装，仅导出内置常用英文词表（建议 pip install cmudict）。")

    # 补充常见技术/混读词与缩写
    extra_en = {
        "wifi": ["W", "AY1", "F", "AY1"],
        "wi-fi": ["W", "AY1", "F", "AY1"],
        "ai": ["EY1", "AY1"],
        "tts": ["T", "IY1", "T", "IY1", "EH1", "S"],
        "onnx": ["AA1", "N", "IH0", "K", "S"],
        "cpu": ["S", "IY1", "P", "IY1", "Y", "UW1"],
        "gpu": ["JH", "IY1", "P", "IY1", "Y", "UW1"],
        "api": ["EY1", "P", "IY1", "AY1"],
        "llm": ["EH1", "L", "EH1", "L", "EH1", "M"],
        "5g": ["F", "AY1", "V", "JH", "IY1"],
        "g": ["JH", "IY1"],
        "a": ["AH0"],
        "i": ["AY1"],
        "ok": ["OW2", "K", "EY1"],
        "app": ["AE1", "P"],
        "ios": ["AY1", "OW1", "EH1", "S"],
        "linux": ["L", "IH1", "N", "AH0", "K", "S"],
        "macos": ["M", "AE1", "K", "OW1", "EH1", "S"],
        "python": ["P", "AY1", "TH", "AA0", "N"],
        "aethertts": ["IY1", "TH", "ER0", "T", "IY1", "T", "IY1", "EH1", "S"],
    }
    for w, phs in extra_en.items():
        if all(f"en_{p}" in fe.tok2id for p in phs):
            en_entries[w] = phs

    en_words_path = out_dir / "en_words.tsv"
    with open(en_words_path, "w", encoding="utf-8", newline="\n") as f:
        for w in sorted(en_entries.keys()):
            f.write(f"{w}\t{' '.join(en_entries[w])}\n")
    return len(en_entries)


def main():
    ap = argparse.ArgumentParser(description="编译 AetherTTS 零依赖静态词典 (zh_chars.tsv / zh_words.tsv / en_words.tsv)")
    ap.add_argument("--out-dir", default="./onnx_export/lexicon", help="静态词典输出目录")
    ap.add_argument("--min-freq", type=int, default=30, help="jieba 词典保留最低词频（pypinyin 多音词全量保留）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fe = BilingualPhonemeFrontend()

    n_chars, n_words, n_ov = build_zh_lexicon(out_dir, fe, min_jieba_freq=args.min_freq)
    n_en = build_en_lexicon(out_dir, fe)

    sizes = {p.name: p.stat().st_size / 1024.0 for p in sorted(out_dir.glob("*.tsv"))}
    tot_mb = sum(sizes.values()) / 1024.0
    print(f"[Lexicon] Built -> {out_dir}")
    print(f"  zh_chars.tsv : {n_chars:,} chars ({sizes['zh_chars.tsv']:.1f} KB)")
    print(f"  zh_words.tsv : {n_words:,} words ({n_ov:,} polyphone overrides, {sizes['zh_words.tsv']:.1f} KB)")
    print(f"  en_words.tsv : {n_en:,} English words ({sizes['en_words.tsv']:.1f} KB)")
    print(f"  Total size   : {tot_mb:.2f} MB (runtime requires ZERO jieba / pypinyin / g2p_en)")


if __name__ == "__main__":
    main()
