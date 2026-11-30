# AetherTTS Multi-Platform & Multi-Language Runtime (Sherpa-ONNX Style)

AetherTTS 提供与 `sherpa-onnx` 同构的 **C++17 核心引擎 + 稳定 C ABI (`libaethertts_c_api`) + 离线编译静态词典 (`onnx_export/lexicon/`)**：

- **零 `jieba` / `pypinyin` / `g2p_en` / `nltk` / `PyTorch` 运行时依赖**：中文分词（与 jieba 数学等价的 DAG 动态规划）、多音字消歧、儿化与一/不/三声变调、中英数词正则化与英文 CMUdict 音素映射全部在 C++17 内以纯标准库实现，仅读取静态 TSV 词典。
- **0 字前端延迟 + 未提交前瞻就地补丁 (`PatchPhonemes`)**：中文字符随到随发，不再在前端 queue 住 2 个字；当后续字符改变多音字/变调/儿化/词界或数字/英文词时，直接向声学引擎未提交的 `L=8` 音素前瞻窗口发送补丁 (`AetherTtsStreamPatchPhonemes`)，已提交生成语音的前缀严格冻结。
- **跨平台**：支持 Linux (`x86_64`, `aarch64`, `armv7`)、macOS (`arm64`, `x86_64`)、Windows (`x64`)、Android NDK、iOS。
- **多语言**：统一通过 `cpp/include/aethertts/c_api.h` 暴露 C ABI，开箱支持 C / C++ / Python (`ctypes`) / Go (`cgo`) / Rust (FFI) / C# (P/Invoke) 等语言调用。

---

## 1. 离线构建静态词典（仅构建资产时运行一次）

仓库 `onnx_export/lexicon/` 已附带预编译词典；如需自定义或重新编译：

```bash
python3 scripts/build_lexicon.py --out-dir ./onnx_export/lexicon --min-freq 30
```

生成：
- `zh_chars.tsv`：20,924 汉字默认拼音与单字词频（CJK 全覆盖 0 `<unk>`）
- `zh_words.tsv`：90,565 中文词条词频 + 全量多音词读音覆盖
- `en_words.tsv`：125,930 英文 CMUdict ARPAbet 词条

---

## 2. 编译 C++17 核心与共享库 (`libaethertts_c_api`)

下载对应平台的 [ONNX Runtime C/C++ SDK](https://github.com/microsoft/onnxruntime/releases)（或解压 NuGet `Microsoft.ML.OnnxRuntime` 包）到 `/path/to/ort_sdk`，然后：

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=/path/to/ort_sdk
cmake --build cpp/build -j
```

编译产物位于 `cpp/build/`：
- `libaethertts_c_api.so` / `.dylib` / `aethertts_c_api.dll`（稳定 C ABI 动态库）
- `aethertts_cli`（独立 C++ 命令行推理工具）
- `aethertts_tests`（单元与端到端 ONNX 流式测试套件）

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
