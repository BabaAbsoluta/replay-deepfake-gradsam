
"""
Grad-SAM analysis for W2V2-AASIST replay attack false positives.
Four analyses following the thesis proposal:
  1. Frequency centroid analysis
  2. Frequency band energy analysis
  3. Layer-wise attribution entropy
  4. Cosine similarity clustering (k-means + ARI)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

# ---------- Load results ----------
data = np.load("gradsam_results.npz", allow_pickle=True)
fp_heatmaps    = data["fp_heatmaps"]      # (100, 80, 404)
fp_layer_maps  = data["fp_layer_maps"]    # (100, 24, 201)
fp_primary     = data["fp_primary_layers"]
tn_heatmaps    = data["tn_heatmaps"]
tn_layer_maps  = data["tn_layer_maps"]
tn_primary     = data["tn_primary_layers"]

N_MELS     = 80
NUM_LAYERS = 24
SR         = 16000

SEED = 42
print(f"Loaded: {len(fp_heatmaps)} FP, {len(tn_heatmaps)} TN samples")
print(f"Heatmap shape: {fp_heatmaps.shape}")
print(f"Layer maps shape: {fp_layer_maps.shape}")

# ---------- Analysis 1: Frequency centroid ----------
print("\n=== Analysis 1: Frequency Centroid ===")

def freq_centroid(heatmaps, n_mels=N_MELS):
    """
    Centre of mass of attribution along frequency axis.
    Returns array of centroid values (0=low freq, N_MELS=high freq).
    """
    mel_bins = np.arange(n_mels)
    centroids = []
    for hmap in heatmaps:
        # Sum over time to get frequency profile
        freq_profile = hmap.sum(axis=1)   # (N_MELS,)
        total = freq_profile.sum()
        if total > 0:
            centroid = np.dot(mel_bins, freq_profile) / total
        else:
            centroid = n_mels / 2
        centroids.append(centroid)
    return np.array(centroids)

fp_centroids = freq_centroid(fp_heatmaps)
tn_centroids = freq_centroid(tn_heatmaps)

print(f"FP centroid: mean={fp_centroids.mean():.2f}, std={fp_centroids.std():.2f}")
print(f"TN centroid: mean={tn_centroids.mean():.2f}, std={tn_centroids.std():.2f}")
print(f"Difference: {fp_centroids.mean() - tn_centroids.mean():.2f} mel bins")

stat, pval = stats.mannwhitneyu(fp_centroids, tn_centroids, alternative="two-sided")
print(f"Mann-Whitney U test: U={stat:.1f}, p={pval:.4f}")
if pval < 0.05:
    direction = "lower" if fp_centroids.mean() < tn_centroids.mean() else "higher"
    print(f"Significant: FP attribution centroid is {direction} frequency than TN (p<0.05)")
else:
    print("Not significant at p<0.05 — centroid distributions overlap substantially")

# ---------- Analysis 2: Frequency band energy ----------
print("\n=== Analysis 2: Frequency Band Energy ===")

# Mel bin ranges (approximate Hz for 16kHz audio, 80 mel bins)
# Bin 0-19: ~0-1kHz (low - room acoustics, mic response)
# Bin 20-49: ~1-4kHz (mid - speech fundamentals)
# Bin 50-79: ~4-8kHz (high - TTS artifacts, sibilants)
bands = {"low (0-1kHz)": (0, 20), "mid (1-4kHz)": (20, 50), "high (4-8kHz)": (50, 80)}

fp_band_energy = {}
tn_band_energy = {}

for band_name, (lo, hi) in bands.items():
    fp_energies = []
    tn_energies = []
    for hmap in fp_heatmaps:
        total = hmap.sum()
        band_e = hmap[lo:hi, :].sum() / (total + 1e-8)
        fp_energies.append(band_e)
    for hmap in tn_heatmaps:
        total = hmap.sum()
        band_e = hmap[lo:hi, :].sum() / (total + 1e-8)
        tn_energies.append(band_e)
    fp_band_energy[band_name] = np.array(fp_energies)
    tn_band_energy[band_name] = np.array(tn_energies)
    stat, pval = stats.mannwhitneyu(fp_energies, tn_energies, alternative="two-sided")
    print(f"  {band_name}:")
    print(f"    FP: {np.mean(fp_energies):.3f}  TN: {np.mean(tn_energies):.3f}  "
          f"diff={np.mean(fp_energies)-np.mean(tn_energies):+.3f}  p={pval:.4f}")

# ---------- Analysis 3: Layer-wise attribution entropy ----------
print("\n=== Analysis 3: Layer-wise Attribution Entropy ===")

def layer_entropy(layer_maps):
    """
    For each sample and layer, compute Shannon entropy of attribution.
    Low entropy = concentrated (model knows where to look).
    High entropy = diffuse (model uncertain).
    Returns (n_samples, n_layers) array.
    """
    entropies = np.zeros((len(layer_maps), NUM_LAYERS))
    for s, lmaps in enumerate(layer_maps):
        for l in range(NUM_LAYERS):
            lmap = lmaps[l]
            norm = lmap / (lmap.sum() + 1e-8)
            entropies[s, l] = -np.sum(norm * np.log(norm + 1e-8))
    return entropies

fp_entropies = layer_entropy(fp_layer_maps)
tn_entropies = layer_entropy(tn_layer_maps)

print(f"Mean entropy across all layers:")
print(f"  FP: {fp_entropies.mean():.3f}  TN: {tn_entropies.mean():.3f}")
stat, pval = stats.mannwhitneyu(
    fp_entropies.mean(axis=1), tn_entropies.mean(axis=1), alternative="two-sided")
print(f"  Mann-Whitney p={pval:.4f}")

print("\nPer-layer entropy (FP vs TN mean):")
for l in range(NUM_LAYERS):
    fp_e = fp_entropies[:, l].mean()
    tn_e = tn_entropies[:, l].mean()
    stat, pval = stats.mannwhitneyu(
        fp_entropies[:, l], tn_entropies[:, l], alternative="two-sided")
    sig = "*" if pval < 0.05 else " "
    print(f"  L{l:02d}: FP={fp_e:.3f} TN={tn_e:.3f} diff={fp_e-tn_e:+.3f} p={pval:.3f} {sig}")

# ---------- Analysis 4: Cosine similarity clustering ----------
print("\n=== Analysis 4: Cosine Similarity Clustering (k-means, k=2) ===")

# Flatten heatmaps to vectors and normalize
fp_flat = fp_heatmaps.reshape(len(fp_heatmaps), -1)
tn_flat = tn_heatmaps.reshape(len(tn_heatmaps), -1)
all_flat = np.vstack([fp_flat, tn_flat])
all_flat_norm = normalize(all_flat, norm="l2")

# True labels: 0=FP, 1=TN
true_labels = np.array([0]*len(fp_heatmaps) + [1]*len(tn_heatmaps))

# K-means with k=2
kmeans = KMeans(n_clusters=2, random_state=SEED, n_init=10)
cluster_labels = kmeans.fit_predict(all_flat_norm)

ari = adjusted_rand_score(true_labels, cluster_labels)
print(f"Adjusted Rand Index (ARI): {ari:.4f}")
print(f"  ARI=1.0: perfect alignment with FP/TN categories")
print(f"  ARI=0.0: random (no structure)")
print(f"  ARI<0:   worse than random")

# Check cluster composition
for c in range(2):
    mask = cluster_labels == c
    n_fp = ((true_labels == 0) & mask).sum()
    n_tn = ((true_labels == 1) & mask).sum()
    print(f"  Cluster {c}: {n_fp} FP, {n_tn} TN")

# ---------- Figures ----------
print("\nGenerating figures...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Grad-SAM Analysis: False Positives vs True Negatives\n"
             "W2V2-AASIST on ReplayDF", fontsize=13)

# Panel 1: Frequency centroids
ax = axes[0, 0]
bins = np.linspace(0, N_MELS, 20)
ax.hist(fp_centroids, bins=bins, alpha=0.6, color="#C62828", label=f"FP (n={len(fp_centroids)})")
ax.hist(tn_centroids, bins=bins, alpha=0.6, color="#2E7D32", label=f"TN (n={len(tn_centroids)})")
ax.axvline(fp_centroids.mean(), color="#C62828", linestyle="--", linewidth=1.5)
ax.axvline(tn_centroids.mean(), color="#2E7D32", linestyle="--", linewidth=1.5)
ax.set_xlabel("Frequency centroid (mel bin)")
ax.set_ylabel("Count")
ax.set_title("1. Attribution Frequency Centroid\n"
             f"FP={fp_centroids.mean():.1f}, TN={tn_centroids.mean():.1f} mel bins")
ax.legend()
ax.grid(alpha=0.3)

# Panel 2: Band energy
ax = axes[0, 1]
band_names = list(bands.keys())
fp_means = [fp_band_energy[b].mean() for b in band_names]
tn_means = [tn_band_energy[b].mean() for b in band_names]
x = np.arange(len(band_names))
w = 0.35
bars1 = ax.bar(x - w/2, fp_means, w, label="FP", color="#C62828", alpha=0.8)
bars2 = ax.bar(x + w/2, tn_means, w, label="TN", color="#2E7D32", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels([b.split("(")[0].strip() for b in band_names])
ax.set_ylabel("Fraction of attribution mass")
ax.set_title("2. Attribution Energy by Frequency Band")
ax.legend()
ax.grid(alpha=0.3, axis="y")

# Panel 3: Layer-wise entropy
ax = axes[1, 0]
layers = np.arange(NUM_LAYERS)
fp_ent_mean = fp_entropies.mean(axis=0)
tn_ent_mean = tn_entropies.mean(axis=0)
fp_ent_std  = fp_entropies.std(axis=0)
tn_ent_std  = tn_entropies.std(axis=0)
ax.plot(layers, fp_ent_mean, color="#C62828", label="FP", linewidth=2)
ax.fill_between(layers, fp_ent_mean-fp_ent_std, fp_ent_mean+fp_ent_std,
                alpha=0.2, color="#C62828")
ax.plot(layers, tn_ent_mean, color="#2E7D32", label="TN", linewidth=2)
ax.fill_between(layers, tn_ent_mean-tn_ent_std, tn_ent_mean+tn_ent_std,
                alpha=0.2, color="#2E7D32")
ax.set_xlabel("Transformer layer")
ax.set_ylabel("Attribution entropy")
ax.set_title("3. Layer-wise Attribution Entropy\n"
             "(higher = more diffuse attention)")
ax.legend()
ax.grid(alpha=0.3)
ax.set_xticks(layers[::2])

# Panel 4: Primary layer distribution
ax = axes[1, 1]
fp_counts = np.bincount(fp_primary, minlength=NUM_LAYERS)
tn_counts = np.bincount(tn_primary, minlength=NUM_LAYERS)
ax.bar(layers - 0.2, fp_counts, 0.4, label="FP", color="#C62828", alpha=0.8)
ax.bar(layers + 0.2, tn_counts, 0.4, label="TN", color="#2E7D32", alpha=0.8)
ax.set_xlabel("Transformer layer")
ax.set_ylabel("Count (primary attribution layer)")
ax.set_title(f"4. Primary Layer Distribution\n"
             f"FP mean={fp_primary.mean():.1f}, TN mean={tn_primary.mean():.1f}")
ax.legend()
ax.grid(alpha=0.3, axis="y")
ax.set_xticks(layers[::2])

plt.tight_layout()
plt.savefig("gradsam_analysis.png", dpi=150, bbox_inches="tight")
print("Saved gradsam_analysis.png")

# Also save a mean heatmap comparison
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
im1 = axes2[0].imshow(fp_heatmaps.mean(axis=0), aspect="auto",
                       origin="lower", cmap="hot")
axes2[0].set_title(f"Mean Grad-SAM Heatmap: False Positives (n={len(fp_heatmaps)})")
axes2[0].set_xlabel("Time frame")
axes2[0].set_ylabel("Mel frequency bin")
plt.colorbar(im1, ax=axes2[0])

im2 = axes2[1].imshow(tn_heatmaps.mean(axis=0), aspect="auto",
                       origin="lower", cmap="hot")
axes2[1].set_title(f"Mean Grad-SAM Heatmap: True Negatives (n={len(tn_heatmaps)})")
axes2[1].set_xlabel("Time frame")
axes2[1].set_ylabel("Mel frequency bin")
plt.colorbar(im2, ax=axes2[1])

plt.suptitle("Average Attribution Heatmaps: Where Does W2V2-AASIST Look?", fontsize=12)
plt.tight_layout()
plt.savefig("gradsam_heatmaps.png", dpi=150, bbox_inches="tight")
print("Saved gradsam_heatmaps.png")
print("\nDone.")
