#!/usr/bin/env python3
"""
前端单元测试（仅标准库）：数字 / 时间等 TN 读法、英文词处理、流式分块一致性、Python <-> C++ 一致性。

    python scripts/test_frontend.py                       # 仅 Python 前端
    python scripts/test_frontend.py --native              # 额外对比 cpp/build/libaethertts_c_api 的 C++ 前端
    python scripts/test_frontend.py -k parity -v          # 只跑流式分块一致性

C++ 一致性用例需要先编译原生库（bindings/README.md），并存在 ./onnx_export（中文）与 ./onnx_export_en（英文）
模型目录；缺少的目录会自动跳过。
"""
import argparse
import json
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.lexicon_frontend import (  # noqa: E402
    LexiconPhonemeFrontend,
    SpeculativeStreamingFrontend,
    normalize_number,
)

LEXICON_DIR = REPO_ROOT / "onnx_export" / "lexicon"
NATIVE_DIRS = []
FRONTENDS = {}


def _frontend(lang: str) -> LexiconPhonemeFrontend:
    if lang not in FRONTENDS:
        FRONTENDS[lang] = LexiconPhonemeFrontend(lexicon_dir=LEXICON_DIR, default_lang=lang)
    return FRONTENDS[lang]


def _text(items):
    return " ".join(v if k == "zh" else " ".join(v) if k == "en" else v for k, v in items)


def _streamed(fe, text, chunk, lang=None, C=4, L=8):
    """模拟下游 C+L 前瞻缓冲：按 chunk 粒度推入（chunk<0 为随机 1~5 字），返回最终音素序列。"""
    sfe = SpeculativeStreamingFrontend(fe, default_lang=lang)
    committed, pending = [], []

    def apply(ups, final):
        for u in ups:
            if u[0] == "append":
                pending.extend(u[1])
            else:
                _, frm, toks = u
                c = len(committed)
                skip = 0
                if frm < c:
                    skip = c - frm
                    frm = c
                local = frm - c
                if local <= len(pending):
                    del pending[local:]
                pending.extend(toks[skip:])
            while len(pending) >= C + L:
                committed.extend(pending[:C])
                del pending[:C]
        if final:
            committed.extend(pending)
            pending.clear()

    if chunk > 0:
        for i in range(0, len(text), chunk):
            apply(sfe.push_text(text[i : i + chunk], len(committed)), False)
    else:
        rng = random.Random(0)
        i = 0
        while i < len(text):
            n = rng.randint(1, 5)
            apply(sfe.push_text(text[i : i + n], len(committed)), False)
            i += n
    apply(sfe.finish(len(committed)), True)
    return committed


ZH_SENTENCES = [
    "你好，请问今天北京银行的行长一会儿见吗？",
    "我们去展览馆看花儿，不要忘记带儿童耳机。",
    "帮我把 Wi-Fi 切换到 5G，2026年增长50%。",
    "现在是北京时间2026年12月1日上午9:30，气温-5℃，湿度50%。",
    "会议改到下午3点半，持续1.5小时，共有12个人参加。",
    "他住在1203室，电话是13800138000，邮编100000。",
    "今天的涨幅达到了12.5%，约3,000元。",
    "请帮我订2张11月30日去上海的票，航班CA1831。",
    "第3季度营收2.5亿元，同比增长15.6%。",
    "1加1等于2，10减3等于7。",
    "温度在18-25度之间，比分是3:1，大约2/3的学生。",
    "我在学Python 3.12版本，用了大约2小时30分钟。",
    "视频分辨率是1080p，帧率60fps，iPhone 15 Pro Max售价9999元。",
    "今天是2026/12/01，星期二，第1个和第2个，2号线，100号。",
    "一个、两个、三个人；两点、两月、两年、两个月、两小时。",
    "温度零下3度到5度，体积约为1.2立方米，速度300km/h。",
    "人民币￥1,299元，美元$99，欧元€12，英镑£7，打7.5折。",
]
EN_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Mr. Smith met Dr. Jones at 3:30 p.m. on Nov. 5th, 2026.",
    "The U.S. economy grew about 2.5% in 2026, reaching $1,500,000,000.",
    "ChatGPT, GitHub, iPhone, macOS, OpenAI and PowerPoint are tech terms.",
    "I don't know what's happening with Wi-Fi 6 and 5G networks.",
    "NASA, FBI, CPU, USB and HTTP are acronyms; US, IT and AM are spelled out.",
    "Call me at 415-555-1234 or visit 1600 Pennsylvania Ave.",
    "It's -5°C outside, about 25°F, and 100km from here.",
    "In the 1990s, the 90s, the 2000s and the 2020s things changed.",
    "He was 3rd, she was 22nd, and I was 1st on 21st Street.",
    "e.g. this means, i.e. that is, etc. etc.",
    "The meeting starts at 9:00 a.m. and ends at 5 pm.",
    "Watch 1080p video on a 4K TV with an OLED display.",
    "The temperature is 72°F and it's 3/4 full.",
    "J. K. Rowling wrote books. Robert B. Smith, Ph.D.",
    "He said no. Then he said yes at 5. The no. 5 bus.",
    "x86, h264, mp3, b2b, iOS 18, iPhone15, Windows11, SQL and NoSQL.",
    "I wanna go, gonna see, 'cause it's kinda fun, y'all.",
    "Version 1.2.3 and 3.14, e.g. 2 items, i.e. both.",
    "St. Louis, Mt. Fuji, Prof. Lee, Dept. of Energy, Jan. 3rd, approx. 5 kg.",
    "It cost $9.99, €5, £1 and ¥20 at 10:15 on 2026-11-30.",
    "COVID-19 cases rose by 1,234 yesterday, AetherTTS runs at 24 kHz.",
    "Plan A and plan B; A B C test; I AM sure.",
    "A cat sat on the mat. It is OK. Next, Hi. How are you? Go. Now!",
    "PyTorch, ONNX, TensorRT, HTTPS, LTE, URI, JSON, YAML and vocoder tokens.",
    "In 1000, 2100, 2500 and 2999, from the 80s, 1990s to 12/01/2026.",
    "Call 555-1234 or 1-800-555-0199 at 9am or 9:30am for $1.00 or $0.50.",
    "Main St. meets St. Louis; U.S.A. to U.K. via CPUs, GPUs, APIs, LLMs and PDFs.",
    "THIS IS A TEST OF ALL CAPS WITH QUANTIZED UNINITIALIZED EMBEDDINGS.",
    "The quick brown fox jumps over the lazy dog and runs into the quiet forest.",
]


class TestNumberZh(unittest.TestCase):
    def check(self, raw, expected, unit="", final=True, next_letter=""):
        self.assertEqual(_text(normalize_number(raw, True, final, next_letter, unit)), expected)

    def test_cardinal_and_zero_rules(self):
        self.check("0", "零")
        self.check("10", "十")
        self.check("15", "十五")
        self.check("20", "二十")
        self.check("100", "一百")
        self.check("101", "一百零一")
        self.check("110", "一百一十")
        self.check("1000", "一千")
        self.check("1001", "一千零一")
        self.check("1010", "一千零一十")
        self.check("12345", "一万二千三百四十五")
        self.check("10001", "一万零一")
        self.check("10010", "一万零一十")
        self.check("100000", "十万")
        self.check("1000000", "一百万")
        self.check("35000000", "三千五百万")
        self.check("100000000", "一亿")
        self.check("1500000000", "十五亿")
        self.check("123456789", "一二三四五六七八九")  # 9 位非整数：按编码逐位读

    def test_year_and_codes(self):
        self.check("2026", "二零二六")
        self.check("2026", "二零二六年", unit="年")
        self.check("1066", "一零六六年", unit="年")
        self.check("1500", "一千五百元", unit="元")
        self.check("1203", "一二零三室", unit="室")
        self.check("302", "三零二路", unit="路")
        self.check("15", "十五号", unit="号")
        self.check("13800138000", "一三八零零一三八零零零")
        self.check("007", "零零七")

    def test_liang(self):
        self.check("2", "两个", unit="个")
        self.check("2", "两点", unit="点")
        self.check("2", "两年", unit="年")
        self.check("2", "两万", unit="万")
        self.check("12", "十二个", unit="个")
        self.check("2", "二月", unit="月")
        self.check("2", "二日", unit="日")
        self.check("2", "二号", unit="号")
        self.assertEqual(_text(normalize_number("2", True, True, "", "个", True)), "二个")

    def test_decimal_percent_currency_temperature(self):
        self.check("3.14", "三点一四")
        self.check("1,000", "一千")
        self.check("1,234,567", "一百二十三万四千五百六十七")
        self.check("1,23", "一 , 二十三")
        self.check("50%", "百分之五十")
        self.check("10-20%", "百分之十到二十")
        self.check("-10", "负十")
        self.check("+86", "加八十六")
        self.check("25°", "二十五度")
        self.check("-5°c", "负五摄氏度")
        self.check("77°f", "七十七华氏度")
        self.check("￥100", "一百元")
        self.check("$9.99", "九点九九美元")

    def test_time_date_range_ratio_fraction(self):
        self.check("12:30", "十二点三十分")
        self.check("12:00", "十二点整")
        self.check("9:05", "九点零五分")
        self.check("23:45:10", "二十三点四十五分十秒")
        self.check("2026-11-30", "二零二六年十一月三十日")
        self.check("11-30", "十一到三十")  # 裸 "11-30" 默认按区间；带 日/号 才是日期
        self.check("11-30", "十一月三十号", unit="号")
        self.check("3/4", "三月四日", unit="日")
        self.check("2026/11", "二零二六年十一月")
        self.check("3-5", "三到五")
        self.check("2026-2028", "二零二六到二零二八")
        self.check("3:1", "三比一")
        self.check("1/2", "二分之一")
        self.check("3/4", "四分之三")
        self.check("5th", "第五")
        self.check("1080", "一零八零", next_letter="p")
        self.check("100", "一百", next_letter="k")
        self.check("1.2.3", "一点二点三")

    def test_streaming_provisional(self):
        # 流式推测读法：悬挂分隔符与未写满的千分位段先不读
        self.check("2026.", "二零二六", final=False)
        self.check("2026.", "二零二六 .", final=True)
        self.check("1,23", "一", final=False)
        self.check("1,230", "一千二百三十", final=False)


class TestNumberEn(unittest.TestCase):
    def check(self, raw, expected, final=True, next_letter=""):
        self.assertEqual(_text(normalize_number(raw, False, final, next_letter)), expected)

    def test_cardinal_year_codes(self):
        self.check("0", "zero")
        self.check("42", "forty two")
        self.check("100", "one hundred")
        self.check("1234567", "one million two hundred thirty four thousand five hundred sixty seven")
        self.check("2026", "twenty twenty six")
        self.check("1990", "nineteen ninety")
        self.check("1905", "nineteen oh five")
        self.check("1066", "ten sixty six")
        self.check("1000", "one thousand")
        self.check("2100", "twenty one hundred")
        self.check("2500", "twenty five hundred")
        self.check("2999", "twenty nine ninety nine")
        self.check("3000", "three thousand")
        self.check("007", "zero zero seven")
        self.check("13800138000", "one three eight zero zero one three eight zero zero zero")

    def test_ordinal_decade_time(self):
        self.check("3rd", "third")
        self.check("22nd", "twenty second")
        self.check("1st", "first")
        self.check("21st", "twenty first")
        self.check("20th", "twentieth")
        self.check("100th", "one hundredth")
        self.check("1990s", "nineteen nineties")
        self.check("90s", "nineties")
        self.check("80s", "eighties")
        self.check("2000s", "two thousands")
        self.check("2020s", "twenty twenties")
        self.check("12:30", "twelve thirty")
        self.check("9:00", "nine o'clock")
        self.check("9:05", "nine oh five")
        self.check("9:30pm", "nine thirty p m")
        self.check("9:30am", "nine thirty a m")
        self.check("3pm", "three p m")

    def test_date_range_fraction_units(self):
        self.check("2026-11-30", "november thirtieth twenty twenty six")
        self.check("12/01/2026", "december first twenty twenty six")
        self.check("11/30", "november thirtieth")
        self.check("2026/11", "november twenty twenty six")
        self.check("555-1234", "five five five , one two three four")
        self.check("415-555-1234", "four one five , five five five , one two three four")
        self.check("1-800-555-0199", "one , eight zero zero , five five five , zero one nine nine")
        self.check("3-5", "three to five")
        self.check("10-20%", "ten to twenty percent")
        self.check("3:1", "three to one")
        self.check("1/2", "one half")
        self.check("3/4", "three quarters")
        self.check("5/6", "five sixths")
        self.check("3/32", "three thirty seconds")
        self.check("3/100", "three hundredths")
        self.check("-5°c", "minus five degrees celsius")
        self.check("72°f", "seventy two degrees fahrenheit")
        self.check("25°", "twenty five degrees")
        self.check("$9.99", "nine dollars ninety nine cents")
        self.check("$1.00", "one dollar")
        self.check("$0.50", "fifty cents")
        self.check("$100", "one hundred dollars")
        self.check("€5", "five euros")
        self.check("£1", "one pound")
        self.check("¥20", "twenty yuan")
        self.check("+3", "plus three")
        self.check("±2", "plus or minus two")
        self.check("1080", "ten eighty", next_letter="p")
        self.check("720", "seven twenty", next_letter="p")
        self.check("264", "two six four", next_letter="x")
        self.check("100", "one hundred", next_letter="k")
        self.check("1,23", "one , twenty three")
        self.check(".5", "zero point five")
        self.check("2.10.13", "two point one zero point one three")


class TestEnglishWords(unittest.TestCase):
    def words(self, text, lang="en"):
        fe = _frontend(lang)
        pids, lids, bids = fe.text_to_ids(text, default_lang=lang)
        return [fe.id2tok[i] for i in pids]

    def test_acronyms_camel_compound(self):
        fe = _frontend("en")
        self.assertEqual(fe.en_word_phonemes("US"), ["en_Y", "en_UW1", "en_EH1", "en_S"])
        self.assertEqual(fe.en_word_phonemes("IT"), ["en_AY1", "en_T", "en_IY1"])
        self.assertEqual(fe.en_word_phonemes("AM"), ["en_EY1", "en_EH1", "en_M"])
        self.assertEqual(fe.en_word_phonemes("CPU")[0], "en_S")  # 词典里的缩略词读法优先
        self.assertEqual(fe.en_word_phonemes("CPUs")[-1], "en_Z")  # 缩略词复数不误切
        self.assertEqual(fe.en_word_phonemes("PDFs")[-1], "en_S")
        self.assertEqual(fe.en_word_phonemes("OSs")[-2:], ["en_IH0", "en_Z"])
        self.assertEqual(fe.en_word_phonemes("A"), ["en_EY1"])  # 单个大写 A 按字母名
        self.assertEqual(fe.en_word_phonemes("a")[0], "en_AH0")  # 小写 a 是冠词
        self.assertEqual(
            fe.en_word_phonemes("GitLab"),
            ["en_G", "en_IH1", "en_T", " ", "en_L", "en_AE1", "en_B"],
        )
        self.assertEqual(fe.en_word_phonemes("chatgpt")[0], "en_CH")  # OOV 复合切分 chat + gpt
        self.assertEqual(fe.en_word_phonemes("xyzzy")[:2], ["en_EH1", "en_K"])  # 无元音兜底字母名

    def test_lexicon_fixes_and_oov_g2p(self):
        fe = _frontend("en")
        self.assertEqual(fe.en_word_phonemes("token"), ["en_T", "en_OW1", "en_K", "en_AH0", "en_N"])
        self.assertEqual(fe.en_word_phonemes("PyTorch")[:2], ["en_P", "en_AY1"])
        self.assertEqual(fe.en_word_phonemes("ONNX"), ["en_AA1", "en_N", "en_IH0", "en_K", "en_S"])
        self.assertEqual(fe.en_word_phonemes("LTE"), ["en_EH1", "en_L", "en_T", "en_IY1", "en_IY1"])
        self.assertEqual(fe.en_word_phonemes("HTTPS")[-2:], ["en_EH1", "en_S"])
        self.assertEqual(fe.en_word_phonemes("vocoder")[:2], ["en_V", "en_OW1"])
        # 2-tier OOV: morphology + LTS (must NOT spell out letter-by-letter)
        q_phs = fe.en_word_phonemes("quantized")
        self.assertNotIn("en_Z", q_phs[:3])
        self.assertEqual(q_phs[-1], "en_D")
        u_phs = fe.en_word_phonemes("uninitialized")
        self.assertEqual(u_phs[:2], ["en_AH2", "en_N"])
        s_phs = fe.en_word_phonemes("suulnnka")
        self.assertLess(len(s_phs), 12)  # LTS 音节化而非 8 个字母拼读

    def test_sentence_context_and_boundaries(self):
        # 9am 中的 a 应读字母 EY1
        t_am = self.words("9am")
        self.assertIn("en_EY1", t_am)
        # 句首 "A cat" 读冠词 AH0；"Plan A" / "A B C" 读字母 EY1
        self.assertEqual(self.words("A cat")[1], "en_AH0")
        self.assertEqual(self.words("Plan A")[-2], "en_EY1")
        self.assertEqual(self.words("A B C")[1], "en_EY1")
        # 2 字母大写词后句号不被吞掉
        self.assertIn(".", self.words("It is OK. Next"))
        self.assertIn(".", self.words("Hi. How"))
        # St. Louis -> saint vs Main St. -> street
        self.assertEqual(self.words("St. Louis")[1:5], ["en_S", "en_EY1", "en_N", "en_T"])
        self.assertEqual(self.words("Main St.")[-6:-1], ["en_S", "en_T", "en_R", "en_IY1", "en_T"])
        # U.S.A. 后不插假句号
        self.assertNotIn(".", self.words("U.S.A. to"))
        # 80s, 不拆成 eighty + s
        t_80s = self.words("in the 80s,")
        self.assertIn(",", t_80s)
        self.assertIn("en_Z", t_80s)
        # 英文长句流式短语边界 boundary_id=3
        fe = _frontend("en")
        _, _, bids = fe.text_to_ids(
            "The quick brown fox jumps over the lazy dog and runs into the forest.", default_lang="en"
        )
        self.assertIn(3, bids)

    def test_abbreviations_possessives_contractions(self):
        t = self.words("Mr. Smith, Dr. Jones, e.g. this, u.s. army")
        self.assertEqual(t[1:6], ["en_M", "en_IH1", "en_S", "en_T", "en_ER0"])  # mister
        self.assertIn("en_F", t)  # for example
        self.assertNotIn("<unk>", t)
        fe = _frontend("en")
        self.assertEqual(fe.en_word_phonemes("box's")[-2:], ["en_IH1", "en_Z"])  # 词干以 x 结尾：IH Z
        self.assertEqual(fe.en_word_phonemes("dogs'")[-1], "en_Z")
        self.assertEqual(fe.en_word_phonemes("don't"), ["en_D", "en_OW1", "en_N", "en_T"])
        self.assertEqual(self.words("’cause it's fine")[1:3], ["en_K", "en_AA1"])  # 弯引号归一化，词首撇号丢弃


class TestStreamingParity(unittest.TestCase):
    def check(self, lang, text):
        fe = _frontend(lang)
        offline = [tuple(x) for x in zip(*fe.text_to_ids(text, default_lang=lang))]
        for chunk in (1, 2, 3, -1, 0):
            self.assertEqual(_streamed(fe, text, chunk, lang), offline, f"{lang} chunk={chunk}: {text}")
        self.assertNotIn(fe.unk_id, [t[0] for t in offline], f"<unk> in: {text}")

    def test_zh(self):
        for s in ZH_SENTENCES:
            self.check("zh", s)

    def test_en(self):
        for s in EN_SENTENCES:
            self.check("en", s)


def _native_tokens(model_dir: Path, text: str):
    import ctypes

    from bindings.python.aethertts_native import NativeAetherEngine

    return NativeAetherEngine(model_dir=str(model_dir)).text_to_tokens(text)


class TestNativeParity(unittest.TestCase):
    """Python 前端与 C++ 前端（libaethertts_c_api）必须给出完全相同的音素序列。"""

    def check_dir(self, model_dir: Path, lang: str, sentences):
        if not model_dir.exists():
            self.skipTest(f"{model_dir} 不存在")
        meta = json.loads((model_dir / "onnx_meta.json").read_text(encoding="utf-8"))
        fe = LexiconPhonemeFrontend(lexicon_dir=model_dir / "lexicon", vocab=meta["vocab"], default_lang=meta.get("language", lang))
        from bindings.python.aethertts_native import NativeAetherEngine

        eng = NativeAetherEngine(model_dir=str(model_dir))
        try:
            for text in sentences:
                py = [tuple(x) for x in zip(*fe.text_to_ids(text, default_lang=lang))]
                cpp = [tuple(t) for t in eng.text_to_tokens(text)]
                self.assertEqual(py, cpp, f"[{lang}] {text}")
        finally:
            eng.close()

    def test_zh(self):
        self.check_dir(REPO_ROOT / "onnx_export", "zh", ZH_SENTENCES)

    def test_en(self):
        self.check_dir(REPO_ROOT / "onnx_export_en", "en", EN_SENTENCES + ZH_SENTENCES[:3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--native", action="store_true", help="同时运行 Python <-> C++ 一致性用例")
    args, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    if not args.native:
        TestNativeParity = None  # noqa: F811  未要求时不加载原生库
    unittest.main()
