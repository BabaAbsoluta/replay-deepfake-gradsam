
"""
Frequency attribution via input gradient saliency spectrogram.
Computes gradient of bonafide logit w.r.t. raw waveform input,
then converts to frequency domain via STFT.
Result: genuine frequency attribution map showing which frequencies
drive the classification decision for FP vs TN samples.
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from scipy import stats
from model import Model

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT = "Pre_trained_models/LA_model.pth"
TARGET_LEN = 64600
SR         = 16000
N_FFT      = 1024
HOP_LENGTH = 160
N_MELS     = 80
MAX_SAMPLES = 273
SEED        = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

def load_audio(path):
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio.astype("float32"), orig_sr=sr, target_sr=16000)
    audio = audio.astype("float32")
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    return audio

def compute_saliency_spectrogram(model, audio_np):
    """
    Compute frequency attribution via input gradient.
    1. Forward pass with grad-enabled input
    2. Backward on bonafide logit
    3. STFT of gradient waveform -> frequency saliency map
    Returns:
        freq_saliency: (n_freqs,) mean saliency per frequency bin
        time_freq_map: (n_freqs, n_frames) full saliency spectrogram
        logits: [spoof_logit, bonafide_logit]
    """
    model.train()
    x = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
    x.requires_grad_(True)

    out = model(x)
    logits = out.detach().cpu().numpy()[0]

    model.zero_grad()
    out[0, 1].backward()

    # Gradient w.r.t. input waveform
    grad = x.grad.detach().cpu().numpy()[0]   # (64600,)

    # STFT of gradient signal -> frequency domain saliency
    grad_stft = librosa.stft(grad, n_fft=N_FFT,
                              hop_length=HOP_LENGTH, window="hann")
    grad_mag = np.abs(grad_stft)              # (n_freqs, n_frames)

    # Mean saliency per frequency bin (averaged over time)
    freq_saliency = grad_mag.mean(axis=1)     # (n_freqs,)

    # Normalize
    if freq_saliency.max() > 0:
        freq_saliency = freq_saliency / freq_saliency.max()

    return freq_saliency, grad_mag, logits

def main():
    print(f"Device: {DEVICE}")

    args = argparse.Namespace()
    model = Model(args, DEVICE).to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    print("Model loaded.")

    # Quick gradient check
    print("\nChecking gradient flow...")
    test = torch.randn(1, TARGET_LEN).to(DEVICE)
    test.requires_grad_(True)
    model.train()
    out = model(test)
    out[0,1].backward()
    print(f"  Input grad nonzero: {test.grad.nonzero().shape[0]}")
    print(f"  Input grad max: {test.grad.abs().max().item():.4f}")

    # Load samples
    data = np.load("gradcam_samples.npz", allow_pickle=True)
    fp_paths  = data["fp_paths"]
    fp_scores = data["fp_scores"]
    tn_paths  = data["tn_paths"]
    tn_scores = data["tn_scores"]

    rng = np.random.default_rng(SEED)
    fp_idx = rng.choice(len(fp_paths), min(MAX_SAMPLES, len(fp_paths)), replace=False)
    tn_idx = rng.choice(len(tn_paths), min(MAX_SAMPLES, len(tn_paths)), replace=False)
    fp_paths_sub = fp_paths[fp_idx]
    tn_paths_sub = tn_paths[tn_idx]

    print(f"\nComputing saliency spectrograms for "
          f"{len(fp_paths_sub)} FP and {len(tn_paths_sub)} TN samples...")

    def run_batch(paths, label):
        freq_saliencies = []
        logits_all = []
        failed = 0
        for i, path in enumerate(paths):
            try:
                audio = load_audio(path)
                freq_sal, _, lgts = compute_saliency_spectrogram(model, audio)
                freq_saliencies.append(freq_sal)
                logits_all.append(lgts)
            except Exception as e:
                print(f"  [{label}] skipped {Path(path).name}: {e}")
                failed += 1
            if (i + 1) % 25 == 0:
                print(f"  [{label}] {i+1}/{len(paths)}")
        print(f"  [{label}] complete. Failed: {failed}")
        return np.array(freq_saliencies), np.array(logits_all)

    fp_saliencies, fp_logits = run_batch(fp_paths_sub, "FP")
    tn_saliencies, tn_logits = run_batch(tn_paths_sub, "TN")

    np.savez("saliency_results.npz",
             fp_saliencies=fp_saliencies, fp_logits=fp_logits,
             fp_paths=fp_paths_sub,
             tn_saliencies=tn_saliencies, tn_logits=tn_logits,
             tn_paths=tn_paths_sub)
    print("\nSaved saliency_results.npz")

    # Frequency axis in Hz
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    # Mean saliency profiles
    fp_mean = fp_saliencies.mean(axis=0)
    tn_mean = tn_saliencies.mean(axis=0)
    fp_std  = fp_saliencies.std(axis=0)
    tn_std  = tn_saliencies.std(axis=0)

    # Statistical comparison per frequency bin
    pvals = np.array([
        stats.mannwhitneyu(fp_saliencies[:, f], tn_saliencies[:, f],
                           alternative="two-sided")[1]
        for f in range(fp_saliencies.shape[1])])
    sig_mask = pvals < 0.05

    # Frequency band analysis
    bands = {
        "sub-bass (0-250Hz)":   (0, 250),
        "bass (250-500Hz)":     (250, 500),
        "low-mid (500-2kHz)":   (500, 2000),
        "high-mid (2-4kHz)":    (2000, 4000),
        "high (4-8kHz)":        (4000, 8000),
    }
    print("\n=== Frequency Band Saliency ===")
    for band_name, (lo_hz, hi_hz) in bands.items():
        mask = (freqs >= lo_hz) & (freqs < hi_hz)
        fp_band = fp_saliencies[:, mask].mean(axis=1)
        tn_band = tn_saliencies[:, mask].mean(axis=1)
        stat, pval = stats.mannwhitneyu(fp_band, tn_band, alternative="two-sided")
        diff = fp_band.mean() - tn_band.mean()
        sig = "*" if pval < 0.05 else " "
        print(f"  {band_name:<25} FP={fp_band.mean():.4f} "
              f"TN={tn_band.mean():.4f} diff={diff:+.4f} "
              f"p={pval:.4f} {sig}")

    # Centroid analysis
    fp_centroids = np.array([
        np.dot(freqs, s) / (s.sum() + 1e-8) for s in fp_saliencies])
    tn_centroids = np.array([
        np.dot(freqs, s) / (s.sum() + 1e-8) for s in tn_saliencies])
    stat, pval = stats.mannwhitneyu(fp_centroids, tn_centroids,
                                    alternative="two-sided")
    print(f"\n=== Frequency Centroid (Hz) ===")
    print(f"  FP: {fp_centroids.mean():.1f} Hz  "
          f"TN: {tn_centroids.mean():.1f} Hz  "
          f"diff={fp_centroids.mean()-tn_centroids.mean():+.1f} Hz  "
          f"p={pval:.4f}")
    if pval < 0.05:
        direction = "lower" if fp_centroids.mean() < tn_centroids.mean() else "higher"
        print(f"  Significant: FP saliency centroid is {direction} frequency (p<0.05)")
    else:
        print(f"  Not significant")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Frequency Saliency Analysis: False Positives vs True Negatives\n"
                 "Gradient of bonafide score w.r.t. raw waveform input -> STFT",
                 fontsize=12)

    # Panel 1: Mean saliency profiles
    ax = axes[0]
    ax.plot(freqs, fp_mean, color="#C62828", label=f"FP (n={len(fp_saliencies)})",
            linewidth=1.5)
    ax.fill_between(freqs, fp_mean-fp_std, fp_mean+fp_std,
                    alpha=0.2, color="#C62828")
    ax.plot(freqs, tn_mean, color="#2E7D32", label=f"TN (n={len(tn_saliencies)})",
            linewidth=1.5)
    ax.fill_between(freqs, tn_mean-tn_std, tn_mean+tn_std,
                    alpha=0.2, color="#2E7D32")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalised saliency")
    ax.set_title("Mean Frequency Saliency Profile\n"
                 "(which frequencies drive the decision)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 8000)

    # Panel 2: Difference profile with significance
    ax = axes[1]
    diff = fp_mean - tn_mean
    ax.plot(freqs, diff, color="black", linewidth=1.5)
    ax.fill_between(freqs, diff, 0,
                    where=diff > 0, alpha=0.4, color="#C62828",
                    label="FP > TN (replay-dominated)")
    ax.fill_between(freqs, diff, 0,
                    where=diff < 0, alpha=0.4, color="#2E7D32",
                    label="TN > FP (artifact-dominated)")
    # Mark significant bins
    sig_freqs = freqs[sig_mask]
    if len(sig_freqs) > 0:
        ax.scatter(sig_freqs,
                   np.zeros_like(sig_freqs),
                   color="black", s=5, zorder=5, label="p<0.05")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("FP saliency − TN saliency")
    ax.set_title("Saliency Difference (FP − TN)\n"
                 "Positive = FP attends here more")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 8000)

    # Panel 3: Frequency centroid distributions
    ax = axes[2]
    bins = np.linspace(0, 8000, 40)
    ax.hist(fp_centroids, bins=bins, alpha=0.6, color="#C62828",
            label=f"FP mean={fp_centroids.mean():.0f}Hz")
    ax.hist(tn_centroids, bins=bins, alpha=0.6, color="#2E7D32",
            label=f"TN mean={tn_centroids.mean():.0f}Hz")
    ax.axvline(fp_centroids.mean(), color="#C62828", linestyle="--", linewidth=2)
    ax.axvline(tn_centroids.mean(), color="#2E7D32", linestyle="--", linewidth=2)
    ax.set_xlabel("Frequency centroid (Hz)")
    ax.set_ylabel("Count")
    ax.set_title(f"Saliency Frequency Centroid\np={pval:.4f}")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("saliency_analysis.png", dpi=150, bbox_inches="tight")
    print("\nSaved saliency_analysis.png")
    print("Done.")

if __name__ == "__main__":
    main()
