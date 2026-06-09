
"""
Acoustic characterisation of high-attribution segments.
For each TN and FP sample, extracts the 200ms window around
the top attributed frame and computes acoustic features.
Goal: identify what acoustic property the model locks onto
in TN samples that is absent or degraded in FP samples.
"""

import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

SR         = 16000
TARGET_LEN = 64600
NUM_LAYERS = 24
WINDOW_MS  = 200    # extract 200ms around top frame
WINDOW_SAMPLES = int(SR * WINDOW_MS / 1000)  # 3200 samples
FRAME_SAMPLES  = 320  # W2V2 frame = 20ms at 16kHz
SEED = 42

np.random.seed(SEED)

def load_audio(path):
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio.astype("float32"),
                                 orig_sr=sr, target_sr=16000)
    audio = audio.astype("float32")
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    return audio

def get_primary_attribution(layer_maps):
    entropies = []
    for i in range(NUM_LAYERS):
        lmap = layer_maps[i]
        n = lmap / (lmap.sum() + 1e-8)
        entropies.append(-np.sum(n * np.log(n + 1e-8)))
    primary = int(np.argmin(entropies))
    return layer_maps[primary]

def extract_segment(audio, top_frame, window_samples=WINDOW_SAMPLES):
    """Extract audio window centred on top attributed frame."""
    centre = top_frame * FRAME_SAMPLES + FRAME_SAMPLES // 2
    start = max(0, centre - window_samples // 2)
    end   = min(len(audio), start + window_samples)
    return audio[start:end]

def compute_features(segment):
    """
    Compute acoustic features on a short audio segment.
    Returns dict of feature name -> scalar value.
    """
    if len(segment) < 512:
        return None

    features = {}

    # 1. Spectral flatness — measures how noise-like vs tonal the signal is
    # TTS artifacts often create unnaturally tonal or flat spectra
    # Range: 0 (pure tone) to 1 (white noise)
    flatness = librosa.feature.spectral_flatness(y=segment)
    features["spectral_flatness"] = float(flatness.mean())

    # 2. Zero crossing rate — measures signal irregularity
    # High ZCR can indicate noise or abrupt transitions
    zcr = librosa.feature.zero_crossing_rate(segment)
    features["zero_crossing_rate"] = float(zcr.mean())

    # 3. RMS energy
    rms = librosa.feature.rms(y=segment)
    features["rms_energy"] = float(rms.mean())

    # 4. Spectral centroid — centre of mass of spectrum in Hz
    centroid = librosa.feature.spectral_centroid(y=segment, sr=SR)
    features["spectral_centroid"] = float(centroid.mean())

    # 5. Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=segment, sr=SR)
    features["spectral_bandwidth"] = float(bandwidth.mean())

    # 6. Spectral rolloff — frequency below which 85% of energy lies
    rolloff = librosa.feature.spectral_rolloff(y=segment, sr=SR)
    features["spectral_rolloff"] = float(rolloff.mean())

    # 7. MFCCs (first 4 coefficients) — capture overall spectral shape
    mfcc = librosa.feature.mfcc(y=segment, sr=SR, n_mfcc=4)
    for j in range(4):
        features[f"mfcc_{j+1}"] = float(mfcc[j].mean())

    # 8. Spectral contrast — difference between peaks and valleys in spectrum
    # TTS vocoders sometimes create unnatural spectral contrast patterns
    try:
        contrast = librosa.feature.spectral_contrast(y=segment, sr=SR, n_bands=4)
        features["spectral_contrast_mean"] = float(contrast.mean())
    except Exception:
        features["spectral_contrast_mean"] = 0.0

    # 9. Pitch regularity via autocorrelation
    # Vocoders sometimes produce unnaturally regular pitch patterns
    if len(segment) >= 1024:
        autocorr = np.correlate(segment, segment, mode="full")
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr / (autocorr[0] + 1e-8)
        # Peak autocorrelation in pitch range (50-500Hz -> 32-320 samples at 16kHz)
        pitch_range = autocorr[32:320]
        features["pitch_regularity"] = float(pitch_range.max())
    else:
        features["pitch_regularity"] = 0.0

    return features

def main():
    # Load Grad-SAM results
    data = np.load("gradsam_results.npz", allow_pickle=True)
    tn_layer_maps = data["tn_layer_maps"]
    tn_paths      = data["tn_paths"]
    tn_logits     = data["tn_logits"]
    fp_layer_maps = data["fp_layer_maps"]
    fp_paths      = data["fp_paths"]
    fp_logits     = data["fp_logits"]

    print(f"Loaded {len(tn_paths)} TN and {len(fp_paths)} FP samples")
    print(f"Extracting {WINDOW_MS}ms segments around top attributed frames...")
    print()

    def process_batch(layer_maps, paths, logits, label):
        all_features = []
        all_bg_features = []  # background (non-attributed) features
        top_frames = []
        concentrations = []
        tts_models = []
        languages = []
        failed = 0

        for i in range(len(paths)):
            try:
                audio = load_audio(paths[i])
                attr = get_primary_attribution(layer_maps[i])

                # Top attributed frame
                top_frame = int(np.argmax(attr))
                concentration = attr[top_frame] / (attr.sum() + 1e-8)

                # Extract high-attribution segment
                segment = extract_segment(audio, top_frame)
                feats = compute_features(segment)
                if feats is None:
                    failed += 1
                    continue

                # Extract background segment (lowest attributed frame)
                bottom_frame = int(np.argmin(attr))
                bg_segment = extract_segment(audio, bottom_frame)
                bg_feats = compute_features(bg_segment)

                all_features.append(feats)
                all_bg_features.append(bg_feats if bg_feats else feats)
                top_frames.append(top_frame)
                concentrations.append(concentration)

                # TTS model and language from path
                path_str = str(paths[i])
                if "/spoof/" in path_str:
                    parts = path_str.split("/spoof/")[-1].split("/")
                    tts_models.append(parts[0])
                    languages.append(parts[1] if len(parts) > 1 else "unknown")
                else:
                    tts_models.append("unknown")
                    languages.append("unknown")

            except Exception as e:
                failed += 1

            if (i + 1) % 50 == 0:
                print(f"  [{label}] {i+1}/{len(paths)}")

        print(f"  [{label}] complete. Failed: {failed}")
        return all_features, all_bg_features, top_frames, concentrations, tts_models, languages

    tn_feats, tn_bg, tn_frames, tn_conc, tn_tts, tn_lang = process_batch(
        tn_layer_maps, tn_paths, tn_logits, "TN")
    fp_feats, fp_bg, fp_frames, fp_conc, fp_tts, fp_lang = process_batch(
        fp_layer_maps, fp_paths, fp_logits, "FP")

    # Convert to arrays
    feature_names = list(tn_feats[0].keys())

    tn_arr = np.array([[f[k] for k in feature_names] for f in tn_feats])
    fp_arr = np.array([[f[k] for k in feature_names] for f in fp_feats])
    tn_bg_arr = np.array([[f[k] for k in feature_names] for f in tn_bg])
    fp_bg_arr = np.array([[f[k] for k in feature_names] for f in fp_bg])

    # Statistical comparison
    print()
    print("=" * 70)
    print("ACOUSTIC FEATURES: HIGH-ATTRIBUTION SEGMENTS (TN vs FP)")
    print("=" * 70)
    print(f"{'Feature':<28} {'TN mean':>10} {'FP mean':>10} {'diff':>10} {'p':>8}")
    print("-" * 70)

    significant_features = []
    for j, feat in enumerate(feature_names):
        tn_vals = tn_arr[:, j]
        fp_vals = fp_arr[:, j]
        stat, pval = stats.mannwhitneyu(tn_vals, fp_vals, alternative="two-sided")
        diff = tn_vals.mean() - fp_vals.mean()
        sig = " *" if pval < 0.05 else "  "
        print(f"  {feat:<26} {tn_vals.mean():>10.4f} {fp_vals.mean():>10.4f} "
              f"{diff:>+10.4f} {pval:>8.4f}{sig}")
        if pval < 0.05:
            significant_features.append((feat, diff, pval))

    print()
    print(f"Significant features (p<0.05): {len(significant_features)}/{len(feature_names)}")

    # TTS model breakdown
    print()
    print("=" * 70)
    print("CONCENTRATION BY TTS MODEL")
    print("=" * 70)
    for tts in ["bark", "vits", "xtts_v1.1", "xtts_v2"]:
        tn_mask = np.array(tn_tts) == tts
        fp_mask = np.array(fp_tts) == tts
        if tn_mask.sum() > 0 and fp_mask.sum() > 0:
            tn_c = np.array(tn_conc)[tn_mask].mean()
            fp_c = np.array(fp_conc)[fp_mask].mean()
            stat, pval = stats.mannwhitneyu(
                np.array(tn_conc)[tn_mask],
                np.array(fp_conc)[fp_mask],
                alternative="two-sided")
            print(f"  {tts:<12}: TN_conc={tn_c:.4f} (n={tn_mask.sum()}) "
                  f"FP_conc={fp_c:.4f} (n={fp_mask.sum()}) "
                  f"p={pval:.4f} {'*' if pval < 0.05 else ''}")

    # Save results
    np.savez("acoustic_analysis.npz",
             tn_features=tn_arr, fp_features=fp_arr,
             tn_bg_features=tn_bg_arr, fp_bg_features=fp_bg_arr,
             feature_names=np.array(feature_names),
             tn_tts=np.array(tn_tts), fp_tts=np.array(fp_tts),
             tn_concentrations=np.array(tn_conc),
             fp_concentrations=np.array(fp_conc))

    # Plots
    n_sig = len(significant_features)
    if n_sig == 0:
        print("No significant features to plot.")
        return

    fig, axes = plt.subplots(1, min(n_sig, 4), figsize=(4*min(n_sig,4), 5))
    if n_sig == 1:
        axes = [axes]
    fig.suptitle("Acoustic Features of High-Attribution Segments\n"
                 "TN (model correct) vs FP (model fooled) — top attributed frame",
                 fontsize=11)

    for idx, (feat, diff, pval) in enumerate(significant_features[:4]):
        ax = axes[idx]
        j = feature_names.index(feat)
        tn_vals = tn_arr[:, j]
        fp_vals = fp_arr[:, j]
        all_vals = np.concatenate([tn_vals, fp_vals])
        bins = np.linspace(all_vals.min(), all_vals.max(), 25)
        ax.hist(tn_vals, bins=bins, alpha=0.6, color="#2E7D32",
                label=f"TN mean={tn_vals.mean():.3f}")
        ax.hist(fp_vals, bins=bins, alpha=0.6, color="#C62828",
                label=f"FP mean={fp_vals.mean():.3f}")
        ax.set_title(f"{feat}\np={pval:.4f}")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("acoustic_features.png", dpi=150, bbox_inches="tight")
    print("\nSaved acoustic_features.png")
    print("Done.")

if __name__ == "__main__":
    main()
