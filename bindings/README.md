# AetherTTS Multi-Platform & Multi-Language Runtime (Sherpa-ONNX Style)

AetherTTS 提供与 `sherpa-onnx` 同构的 **C++17 核心引擎 + 稳定 C ABI (`libaethertts_c_api`) + 离线编译静态词典 (`lexicon/`)**：

- **零 `jieba` / `pypinyin` / `g2p_en` / `nltk` / `PyTorch` 运行时依赖**：中文分词（与 jieba 数学等价的 DAG 动态规划）、多音字消歧、儿化与一/不/三声变调、中英文本正则化 (TN) 与英文 CMUdict 音素映射全部在 C++17 内以纯标准库实现，仅读取静态 TSV 词典。
- **Python 与 C++ 前端逐 token 一致**（`scripts/lexicon_frontend.py` ↔ `cpp/src/lexicon_frontend.cpp`，由 `scripts/test_frontend.py --native` 回归）：
- **中英 TN**：基数 / 小数 / 千分位 / 正负号 / 百分比 / 时间 (`9:30` → 九点三十分) / 日期 (`2026-11-30`、`11/30` → 十一月三十日) / 区间 (`3-5` → 三到五) / 比分 / 分数 / 序数 (`3rd` → third / 第三) / 年代 (`1990s`) / 电话与编码逐位 / 货币 (`$9.99` → nine dollars ninety-nine cents) / 温度 (`-5℃` → 负五摄氏度)；紧跟数字的中文量词并入同一音节串（`2个` → 两个、`第2个` → 第二个、`1203室` 逐位读）。
- **英文**：缩写展开（`Mr.` / `e.g.` / `u.s.` / `Ph.D.`）、全大写缩略词按字母读（US / IT / AM；CPU / NASA 走词典缩略读法）、驼峰词切分（ChatGPT → chat + GPT、OpenAI → open + AI）、OOV 词按词典复合切分（chatgpt → chat + gpt）、标准字母名兜底；人工维护的补充词典 `lexicon/en_extra.tsv`。
- **0 字前端延迟 + 未提交前瞻就地补丁 (`PatchPhonemes`)**：中文字符随到随发，不再在前端 queue 住 2 个字；当后续字符改变多音字/变调/儿化/词界或数字/英文词时，直接向声学引擎未提交的 `L=8` 音素前瞻窗口发送补丁 (`AetherTtsStreamPatchPhonemes`)，已提交生成语音的前缀严格冻结。
- **跨平台**：支持 Linux (`x86_64`, `aarch64`, `armv7`)、macOS (`arm64`, `x86_64`)、Windows (`x64`)、Android NDK、iOS。
- **多语言**：统一通过 `cpp/include/aethertts/c_api.h` 暴露 C ABI，开箱支持 C / C++ / Python (`ctypes`) / Go (`cgo`) / Rust (FFI) / C# (P/Invoke) 等语言调用。

---

## 1. 离线构建静态词典（仅构建资产时运行一次）

仓库 `lexicon/` 已附带预编译词典；如需自定义或重新编译：

```bash
python3 scripts/build_lexicon.py --out-dir ./lexicon --min-freq 30
```

生成 / 维护：
- `zh_chars.tsv`：20,924 汉字默认拼音与单字词频（CJK 全覆盖 0 `<unk>`）
- `zh_words.tsv`：90,565 中文词条词频 + 全量多音词读音覆盖
- `en_words.tsv`：125,930 英文 CMUdict ARPAbet 词条
- `en_extra.tsv`：人工维护的补充词典（CMUdict 缺失的科技词 / 品牌 / 新词），手工编辑即可，在 `en_words.tsv` 之后加载、优先级更高

---

## 2. 编译 C++17 核心与共享库 (`libaethertts_c_api`)

下载对应平台的 [ONNX Runtime C/C++ SDK](https://github.com/microsoft/onnxruntime/releases)（或解压 NuGet `Microsoft.ML.OnnxRuntime` 包）到 `/path/to/ort_sdk`；GitHub 不可达时可从官方 NuGet 包自动获取（头文件 + 软链到当前 Python 环境 pip 版 onnxruntime 的动态库，二者复用同一个 ORT 二进制）：

```bash
python scripts/fetch_ort_sdk.py            # -> cpp/third_party/onnxruntime-<pip 版本>/
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=$(pwd)/cpp/third_party/onnxruntime-1.32.0
cmake --build cpp/build -j
```

（`cmake` 可用 `pip install cmake` 安装。）编译产物位于 `cpp/build/`：
- `libaethertts_c_api.so` / `.dylib` / `aethertts_c_api.dll`（稳定 C ABI 动态库）
- `aethertts_cli`（独立 C++ 命令行推理工具）
- `aethertts_tests`（单元与端到端 ONNX 流式测试套件：前端规则、TN 读法、整句 == 逐字 == 随机分块、C ABI、三段流式数值一致性；中文 / 英文模型目录均可运行）

```bash
./cpp/build/aethertts_tests ./onnx_export        # 中文模型（L=8）
./cpp/build/aethertts_tests ./onnx_export_en     # 英文模型（L=14）
python scripts/test_frontend.py --native         # Python 前端单测 + 与 C++ 前端逐 token 一致性
```

峰值内存（进程 RSS，x86 桌面 / glibc / onnxruntime 1.32 / 2 线程，流式且回调即丢弃音频；ARM 开发板待实测）：
C++ 引擎 W8A32 中文约 `99 MB`、英文约 `101 MB`；`--w8a8`（int8 GEMM）约 `71 / 73 MB`；FP32 与 W8A32 持平。
网页服务进程在此基础上多约 `30 MB`（Python + numpy），且每个用到的「语种 × 精度」组合各占一个引擎。

### 交叉编译示例（嵌入式 Linux ARM64 / Android / macOS）

```bash
# 嵌入式 Linux ARM64 (Cortex-A55/A76)
cmake -S cpp -B cpp/build-arm64 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-aarch64
cmake --build cpp/build-arm64 -j
```

---

## 3. 多语言调用示例

以下示例均从 `./onnx_export` 加载模型。仓库不再附带 `*.onnx`，请先按根目录 [README](../README.md) 运行 `scripts/quantize_qad.py` 或 `scripts/export_onnx.py` 导出（英文模型目录为 `./onnx_export_en`）。

### C++ CLI（模拟 LLM 逐字流式推入）
```bash
./cpp/build/aethertts_cli --model-dir ./onnx_export \
  --text "你好，请问今天北京银行的行长一会儿见吗？帮我把 Wi-Fi 切换到 5G。" \
  --stream-chars 1 --out out_cpp.wav

# 精度：默认 W8A32-QAD（与 FP32 数值等价）；--fp32 加载 FP32 权重；--w8a8 让 INT8 权重走 int8 GEMM
#（激活由 onnxruntime 动态 INT8 量化：峰值内存再降约 28%，但输出与 W8A32 不同，需盲听验收）
./cpp/build/aethertts_cli --model-dir ./onnx_export --w8a8 --text "你好。" --out out_w8a8.wav
```

### C11
```bash
gcc -O2 bindings/c/example.c -Icpp/include -Lcpp/build -laethertts_c_api -Wl,-rpath,cpp/build -o /tmp/aether_c_demo
/tmp/aether_c_demo ./onnx_export
```

### Python（零第三方依赖 `ctypes` 绑定）
```bash
python3 bindings/python/aethertts_native.py --model-dir ./onnx_export --stream-chars 1 --out out_native.wav
```
常用接口：`NativeAetherEngine.text_to_tokens(text)`（C++ 前端：文本 → 音素 id，调试 / 一致性测试）、
`NativeAetherEngine.iter_stream(text, speed, push_chars=1)`（纯流式生成器：按字符推入，逐块产出 float32 裸音频）、
`stream.push_text(text, on_chunk_bytes=cb)`（字节级音频回调，服务端用 `numpy.frombuffer` 零拷贝）。
新增 C ABI：`AetherTtsTextToPhonemes` / `AetherTtsGetLanguage`；`AetherTtsConfig.use_int8` 取 `0` = FP32、`1` = W8A32（默认）、`2` = W8A8
（Python 绑定为 `NativeAetherEngine(..., use_int8=False)` / `w8a8=True`）。网页服务 `scripts/aethertts_server_onnx.py` 默认即走此绑定
（INT8 QAD、逐字符推入纯流式），网页端可选 自动 / 中文 / English，精度可选 W8A32-QAD / W8A8 / FP32（`--precision` 指定默认档）。
或直接通过 `scripts/infer_onnx.py`（自动使用纯标准库静态词典前端，也可加 `--native` 走 C++ 引擎）：
```bash
python3 scripts/infer_onnx.py --onnx-dir ./onnx_export --mode streaming --int8 --stream-chars 1 \
  --text "你好，请问今天北京银行的行长一会儿见吗？" --out out_py.wav
```

### Go (`cgo`)
```bash
cd bindings/go && go run ./examples/main.go ../../onnx_export
```

### Rust (FFI)
```bash
cd bindings/rust && cargo run --release --example stream_tts -- ../../onnx_export
```

### Node.js / TypeScript（零 npm 依赖原生 N-API 扩展）
```bash
cd bindings/nodejs
npm run build
npm run example
```

### C# / .NET / Unity
将 `bindings/csharp/AetherTts.cs` 加入项目，并将对应平台的 `aethertts_c_api` 与 `onnxruntime` 动态库放入运行目录即可调用 `NativeMethods`。
