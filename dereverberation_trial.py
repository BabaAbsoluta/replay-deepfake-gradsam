
"""
Dereverberation trial on high-pitch-regularity FP samples.
Tests whether removing reverberant periodicity causes the model
to correctly classify previously fooled samples (score decreases).
Uses WPE (Weighted Prediction Error) dereverberation via nara_wpe.
"""

import argparse
import numpy as np
import torch
import soundfile as sf
import librosa
from pathlib import Path
from scipy import stats

from model import Model

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT = "Pre_trained_models/LA_model.pth"
TARGET_LEN = 64600
SR         = 16000
SEED       = 42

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

def dereverberate(audio_np, sr=16000):
    """
    Apply single-channel dereverberation via late reverberation spectral subtraction.
    Estimates the reverberant tail by delaying the STFT magnitude and subtracts it.
    This removes the periodic energy introduced by room reflections without
    requiring the large covariance matrices of multi-channel WPE.
    Parameters tuned for typical room reverberation (RT60 ~ 200-500ms).
    """
    import numpy as np

    n_fft = 512
    hop   = 160
    delay_frames = 3   # ~50ms delay before subtracting (skip early reflections)
    alpha = 0.85       # subtraction strength (0=none, 1=full)

    # STFT
    D = librosa.stft(audio_np, n_fft=n_fft, hop_length=hop, window="hann")
    mag   = np.abs(D)
    phase = np.angle(D)

    # Estimate late reverb as delayed + smoothed magnitude
    reverb_est = np.zeros_like(mag)
    for t in range(delay_frames, mag.shape[1]):
        reverb_est[:, t] = mag[:, t - delay_frames]

    # Spectral subtraction: remove estimated reverb energy
    mag_clean = mag - alpha * reverb_est
    mag_clean = np.maximum(mag_clean, 0.1 * mag)  # flooring to avoid artefacts

    # Reconstruct
    D_clean = mag_clean * np.exp(1j * phase)
    dereverb = librosa.istft(D_clean, hop_length=hop, window="hann",
                              length=len(audio_np))

    return dereverb.astype("float32")

def get_score(model, audio_np):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
        out = model(x)
    return float(out[0, 1] - out[0, 0])

def pitch_regularity(audio_np, sr=16000):
    """Compute pitch regularity (autocorrelation peak in pitch range)."""
    if len(audio_np) < 1024:
        return 0.0
    autocorr = np.correlate(audio_np, audio_np, mode="full")
    autocorr = autocorr[len(autocorr)//2:]
    autocorr = autocorr / (autocorr[0] + 1e-8)
    pitch_range = autocorr[32:320]  # 50-500Hz at 16kHz
    return float(pitch_range.max())

def main():
    print(f"Device: {DEVICE}")

    # Load model
    args = argparse.Namespace()
    model = Model(args, DEVICE).to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    print("Model loaded.")

    # Load acoustic analysis to get pitch regularity scores
    acoustic = np.load("acoustic_analysis.npz", allow_pickle=True)
    fp_features = acoustic["fp_features"]
    feature_names = list(acoustic["feature_names"])
    pitch_idx = feature_names.index("pitch_regularity")
    fp_pitch = fp_features[:, pitch_idx]

    # Load FP paths from gradsam results
    gradsam = np.load("gradsam_results.npz", allow_pickle=True)
    fp_paths = gradsam["fp_paths"]

    # Select top 20 most reverberant FP samples
    top20_idx = np.argsort(fp_pitch)[-20:][::-1]
    target_paths = fp_paths[top20_idx]
    target_pitch = fp_pitch[top20_idx]

    print(f"Running dereverberation trial on {len(target_paths)} high-pitch-regularity FP samples")
    print(f"Pitch regularity range: {target_pitch.min():.3f} - "
          f"{target_pitch.max():.3f}")
    print()

    results = []
    for i, path in enumerate(target_paths):
        try:
            audio = load_audio(path)

            # Original score
            orig_score = get_score(model, audio)

            # Dereverberate
            dereverb_audio = dereverberate(audio)

            # Score after dereverberation
            dereverb_score = get_score(model, dereverb_audio)

            # Pitch regularity before and after
            pr_before = pitch_regularity(audio)
            pr_after  = pitch_regularity(dereverb_audio)

            score_change = dereverb_score - orig_score
            pr_change    = pr_after - pr_before

            results.append({
                "path": str(path),
                "orig_score": orig_score,
                "dereverb_score": dereverb_score,
                "score_change": score_change,
                "pr_before": pr_before,
                "pr_after": pr_after,
                "pr_change": pr_change,
                "classification_changed": orig_score > 0 and dereverb_score < 0,
            })

            tts = str(path).split("/spoof/")[-1].split("/")[0]
            lang = str(path).split("/spoof/")[-1].split("/")[1]
            print(f"[{i+1:2d}] {tts}/{lang}")
            print(f"     Score:  {orig_score:+.3f} -> {dereverb_score:+.3f} "
                  f"(change: {score_change:+.3f})")
            print(f"     PitchR: {pr_before:.3f} -> {pr_after:.3f} "
                  f"(change: {pr_change:+.3f})")
            print(f"     Classification changed: {results[-1]['classification_changed']}")

        except Exception as e:
            print(f"[{i+1:2d}] ERROR: {e}")

    if not results:
        print("No results.")
        return

    # Summary statistics
    score_changes = np.array([r["score_change"] for r in results])
    pr_changes    = np.array([r["pr_change"]    for r in results])
    n_changed     = sum(r["classification_changed"] for r in results)

    print()
    print("=" * 60)
    print("DEREVERBERATION TRIAL RESULTS")
    print("=" * 60)
    print(f"Samples tested: {len(results)}")
    print(f"Score change: mean={score_changes.mean():+.3f}, "
          f"std={score_changes.std():.3f}")
    print(f"Scores decreased (model more suspicious): "
          f"{(score_changes < 0).sum()}/{len(results)} "
          f"({(score_changes < 0).mean()*100:.1f}%)")
    print(f"Classifications flipped FP->TN: "
          f"{n_changed}/{len(results)} "
          f"({n_changed/len(results)*100:.1f}%)")
    print(f"Pitch regularity change: mean={pr_changes.mean():+.3f}, "
          f"std={pr_changes.std():.3f}")

    # Statistical test
    t, p = stats.ttest_1samp(score_changes, 0)
    print(f"T-test vs zero change: t={t:.3f}, p={p:.4f}")

    # Correlation between pitch regularity reduction and score change
    if len(pr_changes) > 3:
        r, p_corr = stats.pearsonr(pr_changes, score_changes)
        print(f"Correlation (PR change vs score change): r={r:.3f}, p={p_corr:.4f}")
        print("(Negative r means: more PR reduction -> more score decrease, as expected)")

    # Save results
    np.save("dereverberation_trial.npy",
            np.array(results, dtype=object), allow_pickle=True)
    print("Saved to dereverberation_trial.npy")

if __name__ == "__main__":
    main()
