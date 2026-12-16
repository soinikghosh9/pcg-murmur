"""Stage 5: parameter count and CPU cost per second of audio (log-mel front end included).
Streaming TCN: each new 1-s chunk is processed with (receptive field - 1) frames of cached left
context, so output equals the offline causal pass.  The non-causal CNN needs a full 4-s window; its
cost is reported per window and per second at a 1-s hop.   py bench_latency.py"""
import json
import time

import numpy as np
import torch
import torchaudio

from pcgm.models import CNN, CausalTCN, n_params
from pcgm.paths import FS, RESULTS

MEL = torchaudio.transforms.MelSpectrogram(sample_rate=FS, n_fft=256, win_length=100, hop_length=40,
                                           f_min=20.0, f_max=2000.0, n_mels=64, power=2.0)


def timeit(fn, n=200, warm=20):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e3), float(np.percentile(t, 95) * 1e3)


@torch.inference_mode()
def main():
    out = {"cpu": torch.backends.cpu.get_cpu_capability(), "torch": torch.__version__}
    tcn, cnn = CausalTCN().eval(), CNN().eval()
    ctx = tcn.receptive - 1
    for threads in (1, 4):
        torch.set_num_threads(threads)
        audio_1s = torch.randn(FS + 256)           # 1 s plus STFT overlap
        audio_4s = torch.randn(4 * FS)
        feat_ctx = torch.randn(1, 64, ctx + 100)
        r = {}
        r["mel_1s_ms"] = timeit(lambda: torch.log(MEL(audio_1s) + 1e-8))
        r["tcn_chunk_1s_ms"] = timeit(lambda: tcn.frames(feat_ctx))
        r["cnn_window_4s_ms"] = timeit(lambda: cnn(torch.randn(1, 64, 400)))
        r["tcn_total_per_s_audio_ms"] = r["mel_1s_ms"][0] + r["tcn_chunk_1s_ms"][0]
        r["cnn_total_per_s_audio_ms_hop1s"] = r["mel_1s_ms"][0] + r["cnn_window_4s_ms"][0]
        out[f"threads_{threads}"] = r
    # check streaming == offline for the TCN
    x = torch.randn(1, 64, 1000)
    full = tcn.frames(x)
    stream = torch.cat([tcn.frames(x[:, :, max(0, s - ctx):s + 100])[:, :, -min(100, x.shape[2] - s):]
                        for s in range(0, 1000, 100)], 2)
    out["tcn_stream_equals_offline_maxabs"] = float((full - stream).abs().max())
    out["params"] = {"tcn": n_params(tcn), "cnn": n_params(cnn)}
    out["tcn_receptive_field_frames"] = tcn.receptive
    out["tcn_algorithmic_latency_ms"] = 25 + 10          # one STFT window + one hop
    out["cnn_algorithmic_latency_ms"] = 4000             # needs a full 4-s window
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "latency.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
