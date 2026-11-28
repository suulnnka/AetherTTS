use aethertts::Engine;
use std::env;

fn main() {
    let model_dir = env::args().nth(1).unwrap_or_else(|| "../../onnx_export".to_string());
    let engine = Engine::new(&model_dir, true, 2).expect("create engine");
    let mut stream = engine.create_stream(1.0).expect("create stream");

    let mut total_samples: usize = 0;
    let mut chunks: usize = 0;
    let text = "你好，请问今天北京银行的行长一会儿见吗？";
    for ch in text.chars() {
        let piece = ch.to_string();
        stream
            .push_text(&piece, |samples, _| {
                if !samples.is_empty() {
                    total_samples += samples.len();
                    chunks += 1;
                }
                true
            })
            .expect("push_text");
    }
    stream
        .finish(|samples, _| {
            if !samples.is_empty() {
                total_samples += samples.len();
                chunks += 1;
            }
            true
        })
        .expect("finish");

    let st = stream.stats();
    let dur = (total_samples as f64) / (engine.sample_rate() as f64);
    println!(
        "[Rust FFI Streaming] sr={} | phonemes={} | chunks={} | audio={:.2}s | TTFA={:.1}ms | total={:.1}ms | RTF={:.3} | patches={}",
        engine.sample_rate(),
        st.total_phonemes,
        chunks,
        dur,
        st.ttfa_ms,
        st.total_ms,
        (st.total_ms / 1000.0) / dur,
        st.patches_applied
    );
}
