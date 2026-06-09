
"""
Grad-SAM faithfulness validation.
Two tests from Barkan et al. (2021) and Wang et al. (2024):

1. Occlusion test: zero out top 10% attributed time frames in FP samples,
   check that bonafide score decreases (spoof score increases).
   If attribution is faithful, removing attended regions should hurt confidence.

2. Randomisation test: compare attribution maps from trained vs random model.
   Faithful attributions should differ substantially between the two.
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
N_MELS     = 80
NUM_LAYERS = 24
OCCLUSION_FRACTION = 0.10   # zero out top 10% attributed frames
N_OCCLUSION = 100           # number of FP samples to test
N_RANDOM    = 50            # number of samples for randomisation test
SEED        = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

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

import types

def load_model(trained=True):
    args = argparse.Namespace()
    model = Model(args, DEVICE).to(DEVICE)
    if trained:
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
    # else: random weights (default PyTorch initialisation)
    return model

def patch_model(model):
    """Force slow path and patch dropout to capture attn_probs."""
    ssl_model = model.ssl_model.model
    attn_probs = {}
    original_forwards = {}

    for layer_idx in range(NUM_LAYERS):
        attn = ssl_model.encoder.layers[layer_idx].self_attn
        attn.onnx_trace = True
        dropout_module = attn.dropout_module
        original_forwards[layer_idx] = dropout_module.forward

        def make_capturing(idx, orig):
            def capturing(x):
                if x.dim() == 3:
                    attn_probs[idx] = x
                return orig(x)
            return capturing

        dropout_module.forward = make_capturing(
            layer_idx, original_forwards[layer_idx])

    return attn_probs, original_forwards

def restore_model(model, original_forwards):
    ssl_model = model.ssl_model.model
    for layer_idx in range(NUM_LAYERS):
        attn = ssl_model.encoder.layers[layer_idx].self_attn
        attn.dropout_module.forward = original_forwards[layer_idx]

def get_score(model, audio_np):
    """Get bonafide - spoof score for one sample."""
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
        out = model(x)
    return float(out[0, 1] - out[0, 0])

def compute_layer_map(model, attn_probs_dict, audio_np):
    """
    Compute Grad-SAM layer maps for one sample.
    Returns (NUM_LAYERS, seq_len) array.
    """
    model.train()
    attn_probs_dict.clear()
    x = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
    out = model(x)
    bonafide_score = out[0, 1]
    seq_len = None

    layer_maps = {}
    for layer_idx, attn_p in attn_probs_dict.items():
        try:
            grad = torch.autograd.grad(
                bonafide_score, attn_p,
                retain_graph=True, allow_unused=True,
                create_graph=False)[0]
        except Exception:
            continue
        if grad is None:
            continue
        if seq_len is None:
            seq_len = attn_p.shape[-1]
        attn_np = attn_p.detach().cpu()
        grad_np = grad.detach().cpu()
        gradsam = F.relu(attn_np * grad_np)
        gradsam = gradsam.mean(dim=0)
        gradsam = gradsam.sum(dim=-1).numpy()
        if gradsam.max() > 0:
            gradsam = gradsam / gradsam.max()
        layer_maps[layer_idx] = gradsam

    if seq_len is None:
        return np.zeros((NUM_LAYERS, 201))

    result = np.zeros((NUM_LAYERS, seq_len))
    for idx, lmap in layer_maps.items():
        result[idx] = lmap
    return result

def get_primary_attribution(layer_maps):
    """Get attribution from primary layer (lowest entropy)."""
    entropies = []
    for i in range(NUM_LAYERS):
        lmap = layer_maps[i]
        n = lmap / (lmap.sum() + 1e-8)
        entropies.append(-np.sum(n * np.log(n + 1e-8)))
    primary = int(np.argmin(entropies))
    return layer_maps[primary], primary


# ============================================================
# TEST 1: OCCLUSION
# ============================================================
def run_occlusion_test(model, attn_probs_dict, fp_paths, n=100):
    """
    For each FP sample:
    1. Compute Grad-SAM attribution
    2. Zero out top OCCLUSION_FRACTION of frames
    3. Rerun model on occluded audio
    4. Check if bonafide score decreased (spoof score increased)
    """
    print(f"\n=== Test 1: Occlusion (n={n}) ===")
    print(f"Zeroing top {OCCLUSION_FRACTION*100:.0f}% attributed time frames")
    print("Hypothesis: removing attended regions should decrease bonafide score")
    print()

    score_changes = []
    original_scores = []
    occluded_scores = []
    n_frames_zeroed = []

    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(fp_paths), min(n, len(fp_paths)), replace=False)

    for i, idx in enumerate(indices):
        try:
            audio = load_audio(fp_paths[idx])

            # Original score
            orig_score = get_score(model, audio)

            # Get attribution
            layer_maps = compute_layer_map(model, attn_probs_dict, audio)
            attribution, _ = get_primary_attribution(layer_maps)

            # Find top 10% frames by attribution
            n_frames = len(attribution)
            n_zero = max(1, int(n_frames * OCCLUSION_FRACTION))
            top_frames = np.argsort(attribution)[-n_zero:]

            # Map frames to waveform samples (W2V2 stride = 320)
            audio_occluded = audio.copy()
            for frame in top_frames:
                start = frame * 320
                end = min(start + 320, len(audio_occluded))
                audio_occluded[start:end] = 0.0

            # Score after occlusion
            occ_score = get_score(model, audio_occluded)

            score_change = occ_score - orig_score
            score_changes.append(score_change)
            original_scores.append(orig_score)
            occluded_scores.append(occ_score)
            n_frames_zeroed.append(n_zero)

        except Exception as e:
            print(f"  skipped {Path(fp_paths[idx]).name}: {e}")

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(indices)} done, "
                  f"mean score change so far: {np.mean(score_changes):+.3f}")

    score_changes = np.array(score_changes)
    original_scores = np.array(original_scores)
    occluded_scores = np.array(occluded_scores)

    n_decreased = (score_changes < 0).sum()
    n_increased = (score_changes > 0).sum()

    print(f"\nResults:")
    print(f"  Mean original score:  {original_scores.mean():+.3f}")
    print(f"  Mean occluded score:  {occluded_scores.mean():+.3f}")
    print(f"  Mean score change:    {score_changes.mean():+.3f}")
    print(f"  Std score change:     {score_changes.std():.3f}")
    print(f"  Score decreased (attribution was useful): "
          f"{n_decreased}/{len(score_changes)} "
          f"({n_decreased/len(score_changes)*100:.1f}%)")
    print(f"  Score increased (attribution was noise):  "
          f"{n_increased}/{len(score_changes)} "
          f"({n_increased/len(score_changes)*100:.1f}%)")

    # One-sample t-test: is mean change significantly negative?
    t_stat, pval = stats.ttest_1samp(score_changes, 0)
    print(f"  One-sample t-test (H0: no change): t={t_stat:.3f}, p={pval:.4f}")
    if pval < 0.05 and score_changes.mean() < 0:
        print(f"  VALIDATED: occlusion significantly decreases bonafide score (p<0.05)")
        print(f"  Grad-SAM attributions are pointing at regions the model uses.")
    elif pval < 0.05 and score_changes.mean() > 0:
        print(f"  UNEXPECTED: occlusion increases bonafide score.")
        print(f"  Attribution may be pointing at regions that suppress bonafide classification.")
    else:
        print(f"  NOT VALIDATED: occlusion does not significantly change score.")
        print(f"  Attribution may not reflect what the model actually uses.")

    return score_changes, original_scores, occluded_scores


# ============================================================
# TEST 2: RANDOMISATION
# ============================================================
def run_randomisation_test(trained_model, trained_attn_probs,
                            fp_paths, n=50):
    """
    Compare Grad-SAM attribution maps between:
    - Trained model (fine-tuned W2V2-AASIST)
    - Randomly initialised model (same architecture, random weights)
    Faithful attributions should differ substantially.
    Metric: rank correlation between trained and random attribution vectors.
    Low correlation = attributions reflect learned weights, not just input structure.
    """
    print(f"\n=== Test 2: Randomisation (n={n}) ===")
    print("Comparing trained vs random model attribution maps")
    print("Hypothesis: correlations should be low if attribution is faithful")
    print()

    # Load random model and patch it
    print("Loading randomly initialised model...")
    random_model = load_model(trained=False)
    random_attn_probs, random_orig_fwds = patch_model(random_model)
    print("Random model loaded.")

    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(fp_paths), min(n, len(fp_paths)), replace=False)

    correlations = []
    trained_entropies = []
    random_entropies = []

    for i, idx in enumerate(indices):
        try:
            audio = load_audio(fp_paths[idx])

            # Trained model attribution
            trained_maps = compute_layer_map(
                trained_model, trained_attn_probs, audio)
            trained_attr, _ = get_primary_attribution(trained_maps)

            # Random model attribution
            random_maps = compute_layer_map(
                random_model, random_attn_probs, audio)
            random_attr, _ = get_primary_attribution(random_maps)

            # Rank correlation between the two attribution vectors
            corr, _ = stats.spearmanr(trained_attr, random_attr)
            correlations.append(corr)

            # Entropy of each
            t_ent = trained_maps.mean(axis=0)
            t_norm = t_ent / (t_ent.sum() + 1e-8)
            trained_entropies.append(-np.sum(t_norm * np.log(t_norm + 1e-8)))

            r_ent = random_maps.mean(axis=0)
            r_norm = r_ent / (r_ent.sum() + 1e-8)
            random_entropies.append(-np.sum(r_norm * np.log(r_norm + 1e-8)))

        except Exception as e:
            print(f"  skipped {Path(fp_paths[idx]).name}: {e}")

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(indices)} done, "
                  f"mean correlation so far: {np.mean(correlations):.3f}")

    correlations = np.array(correlations)
    trained_entropies = np.array(trained_entropies)
    random_entropies = np.array(random_entropies)

    print(f"\nResults:")
    print(f"  Mean Spearman rank correlation: {correlations.mean():.3f} "
          f"(std={correlations.std():.3f})")
    print(f"  Correlation range: [{correlations.min():.3f}, "
          f"{correlations.max():.3f}]")
    print(f"  % samples with |corr| < 0.3 (low similarity): "
          f"{(np.abs(correlations) < 0.3).mean()*100:.1f}%")

    # Test if mean correlation is significantly different from 0
    t_stat, pval = stats.ttest_1samp(correlations, 0)
    print(f"  T-test vs zero correlation: t={t_stat:.3f}, p={pval:.4f}")

    print(f"\n  Trained model mean entropy:  {trained_entropies.mean():.3f}")
    print(f"  Random model mean entropy:   {random_entropies.mean():.3f}")

    if np.abs(correlations.mean()) < 0.3:
        print(f"\n  VALIDATED: low correlation ({correlations.mean():.3f}) "
              f"between trained and random attributions.")
        print(f"  Grad-SAM maps reflect learned model weights, not just input.")
    else:
        print(f"\n  CAUTION: moderate/high correlation ({correlations.mean():.3f}).")
        print(f"  Attributions may partly reflect input structure "
              f"rather than learned weights.")

    restore_model(random_model, random_orig_fwds)
    return correlations, trained_entropies, random_entropies


# ============================================================
# PLOTS
# ============================================================
def make_plots(score_changes, orig_scores, occ_scores,
               correlations, trained_ents, random_ents):

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Grad-SAM Faithfulness Validation\n"
                 "W2V2-AASIST on ReplayDF False Positives", fontsize=12)

    # Panel 1: Score change distribution (occlusion)
    ax = axes[0]
    bins = np.linspace(score_changes.min()-0.5, score_changes.max()+0.5, 30)
    ax.hist(score_changes, bins=bins, color="#1565C0", alpha=0.8, edgecolor="white")
    ax.axvline(0, color="black", linewidth=1.5, linestyle="--", label="no change")
    ax.axvline(score_changes.mean(), color="red", linewidth=2,
               linestyle="-", label=f"mean={score_changes.mean():+.3f}")
    ax.set_xlabel("Score change after occlusion\n(negative = bonafide score decreased)")
    ax.set_ylabel("Count")
    ax.set_title("Test 1: Occlusion\nDoes removing top-attributed region hurt confidence?")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Panel 2: Original vs occluded scores
    ax = axes[1]
    ax.scatter(orig_scores, occ_scores, alpha=0.4, s=20, color="#1565C0")
    lim_min = min(orig_scores.min(), occ_scores.min()) - 0.5
    lim_max = max(orig_scores.max(), occ_scores.max()) + 0.5
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            "k--", linewidth=1, label="no change line")
    ax.set_xlabel("Original bonafide score")
    ax.set_ylabel("Occluded bonafide score")
    ax.set_title("Test 1: Original vs Occluded Scores\n"
                 "Points below diagonal = score decreased (good)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Panel 3: Correlation distribution (randomisation)
    ax = axes[2]
    bins = np.linspace(-1, 1, 30)
    ax.hist(correlations, bins=bins, color="#6A1B9A", alpha=0.8, edgecolor="white")
    ax.axvline(0, color="black", linewidth=1.5, linestyle="--", label="zero correlation")
    ax.axvline(correlations.mean(), color="red", linewidth=2,
               label=f"mean={correlations.mean():.3f}")
    ax.set_xlabel("Spearman rank correlation\n(trained vs random model)")
    ax.set_ylabel("Count")
    ax.set_title("Test 2: Randomisation\nDo attributions reflect learned weights?")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("faithfulness_validation.png", dpi=150, bbox_inches="tight")
    print("Saved faithfulness_validation.png")


# ============================================================
# MAIN
# ============================================================
def main():
    print(f"Device: {DEVICE}")

    # Load trained model and patch
    print("Loading trained model...")
    trained_model = load_model(trained=True)
    trained_attn_probs, trained_orig_fwds = patch_model(trained_model)
    print("Trained model loaded and patched.")

    # Load FP sample list
    data = np.load("gradcam_samples.npz", allow_pickle=True)
    fp_paths = data["fp_paths"]
    print(f"FP samples available: {len(fp_paths)}")

    # Run occlusion test
    score_changes, orig_scores, occ_scores = run_occlusion_test(
        trained_model, trained_attn_probs, fp_paths, n=N_OCCLUSION)

    # Run randomisation test
    correlations, trained_ents, random_ents = run_randomisation_test(
        trained_model, trained_attn_probs, fp_paths, n=N_RANDOM)

    # Save results
    np.savez("faithfulness_results.npz",
             score_changes=score_changes,
             orig_scores=orig_scores,
             occ_scores=occ_scores,
             correlations=correlations,
             trained_entropies=trained_ents,
             random_entropies=random_ents)
    print("\nSaved faithfulness_results.npz")

    # Plots
    make_plots(score_changes, orig_scores, occ_scores,
               correlations, trained_ents, random_ents)

    # Final summary
    print("\n" + "="*60)
    print("FAITHFULNESS SUMMARY")
    print("="*60)
    print(f"Occlusion: mean score change = {score_changes.mean():+.3f} "
          f"({'VALIDATED' if score_changes.mean() < 0 else 'NOT VALIDATED'})")
    print(f"Randomisation: mean correlation = {correlations.mean():.3f} "
          f"({'VALIDATED' if abs(correlations.mean()) < 0.3 else 'CAUTION'})")

    restore_model(trained_model, trained_orig_fwds)
    print("\nDone.")

if __name__ == "__main__":
    main()
