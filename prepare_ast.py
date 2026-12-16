"""AST input features: 4 kHz PCG resampled to 16 kHz, then the Kaldi fbank AST was pretrained on
(128 mel bins, 25 ms Hann window, 10 ms shift) and AST's AudioSet normalisation.  Mel bins above
2 kHz (the original Nyquist) hold no signal; this is recorded in the README.   py prepare_ast.py"""
import numpy as np
import pandas as pd
import torch
import torchaudio.compliance.kaldi as kaldi
import torchaudio.functional as AF

from pcgm.paths import DATA, FEAT, FS

MEAN, STD = -4.2677393, 4.5689974          # ASTFeatureExtractor defaults (AudioSet)


def main():
    out = FEAT / "ast"
    out.mkdir(parents=True, exist_ok=True)
    for r in pd.read_csv(DATA / "recordings.csv").rec:
        x = torch.from_numpy(np.load(FEAT / "wav" / f"{r}.npy"))
        x16 = AF.resample(x, FS, 16000)
        fb = kaldi.fbank(x16[None], sample_frequency=16000, window_type="hanning", num_mel_bins=128,
                         htk_compat=True, use_energy=False, dither=0.0, frame_shift=10)
        np.save(out / f"{r}.npy", ((fb - MEAN) / (2 * STD)).T.contiguous().numpy().astype(np.float32))
    print("ast features written")


if __name__ == "__main__":
    main()
