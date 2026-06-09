"""
Subset evaluation of W2V2-AASIST on ASVspoof 2019 LA eval and ReplayDF.
Reproduces the replay-induced EER degradation reported in Müller et al. (2025).
"""
import os
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import soundfile as sf
import librosa
import matplotlib.pyplot as plt

from model import Model

# ---------- Config ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT = 'Pre_trained_models/LA_model.pth'
TARGET_LEN = 64600           # 4 seconds at 16 kHz
N_PER_CATEGORY = 2000          # samples per category
SEED = 42

ASVSPOOF_ROOT = Path(os.path.expanduser(
    '~/.cache/kagglehub/datasets/awsaf49/asvpoof-2019-dataset/versions/1/LA/LA'
))
REPLAYDF_ROOT = Path(os.path.expanduser('~/replaydf/wav'))

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------- Audio loading ----------
def load_audio(path):
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000)
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    return audio.astype(np.float32)

def score(model, path):
    x = torch.from_numpy(load_audio(path)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x).cpu().numpy()[0]
    return float(out[1] - out[0])   # positive = more bonafide-like

# ---------- File collection ----------
def get_asvspoof_files(n=50):
    protocol = ASVSPOOF_ROOT / 'ASVspoof2019_LA_cm_protocols' / 'ASVspoof2019.LA.cm.eval.trl.txt'
    flac_dir = ASVSPOOF_ROOT / 'ASVspoof2019_LA_eval' / 'flac'
    bonafide, spoof = [], []
    with open(protocol) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            file_id, label = parts[1], parts[4]
            fpath = flac_dir / f'{file_id}.flac'
            (bonafide if label == 'bonafide' else spoof).append(fpath)
    random.shuffle(bonafide)
    random.shuffle(spoof)
    return bonafide[:n], spoof[:n]

def get_replaydf_files(n=50):
    spoof_files = list(REPLAYDF_ROOT.rglob('spoof/**/*.wav'))
    benign_files = list(REPLAYDF_ROOT.rglob('benign/**/*.wav'))
    random.shuffle(spoof_files)
    random.shuffle(benign_files)
    return benign_files[:n], spoof_files[:n]

# ---------- EER ----------
def compute_eer(bonafide_scores, spoof_scores):
    """Simple EER: scan thresholds, find where FAR == FRR."""
    scores = np.array(list(bonafide_scores) + list(spoof_scores))
    labels = np.array([1]*len(bonafide_scores) + [0]*len(spoof_scores))
    thresholds = np.sort(np.unique(scores))
    min_diff, eer = 1.0, 1.0
    for t in thresholds:
        far = np.mean((scores >= t) & (labels == 0))
        frr = np.mean((scores <  t) & (labels == 1))
        if abs(far - frr) < min_diff:
            min_diff, eer = abs(far - frr), (far + frr) / 2
    return eer * 100

# ---------- Plot ----------
def plot_distributions(results, asv_eer, rdf_eer):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    # Common bin edges so the two plots are directly comparable
    all_scores = np.concatenate(list(results.values()))
    bins = np.linspace(all_scores.min() - 1, all_scores.max() + 1, 30)

    # Left panel: clean ASVspoof
    ax = axes[0]
    ax.hist(results['ASVspoof_bonafide'], bins=bins, alpha=0.6,
            label=f'Bonafide (n={len(results["ASVspoof_bonafide"])})', color='#2E7D32')
    ax.hist(results['ASVspoof_spoof'], bins=bins, alpha=0.6,
            label=f'Spoof (n={len(results["ASVspoof_spoof"])})', color='#C62828')
    ax.axvline(0, color='k', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.set_title(f'Clean ASVspoof 2019 LA  —  EER = {asv_eer:.1f}%\n(Müller reports 4.7% on full eval)')
    ax.set_xlabel('Score (bonafide logit − spoof logit)')
    ax.set_ylabel('Count')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)

    # Right panel: ReplayDF
    ax = axes[1]
    ax.hist(results['ReplayDF_benign'], bins=bins, alpha=0.6,
            label=f'Benign replayed (n={len(results["ReplayDF_benign"])})', color='#2E7D32')
    ax.hist(results['ReplayDF_spoof'], bins=bins, alpha=0.6,
            label=f'Spoof replayed (n={len(results["ReplayDF_spoof"])})', color='#C62828')
    ax.axvline(0, color='k', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.set_title(f'ReplayDF  —  EER = {rdf_eer:.1f}%\n(Müller reports 18.2% on full dataset)')
    ax.set_xlabel('Score (bonafide logit − spoof logit)')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)

    fig.suptitle('W2V2-AASIST: Replay attacks degrade separation between bonafide and spoof',
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig('subset_eval_plot.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved to subset_eval_plot.png")

# ---------- Main ----------
def main():
    args = argparse.Namespace()
    model = Model(args, DEVICE).to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"Model loaded on {DEVICE}\n")

    print(f"Sampling {N_PER_CATEGORY} files per category...")
    asv_bonafide, asv_spoof = get_asvspoof_files(N_PER_CATEGORY)
    rdf_benign, rdf_spoof   = get_replaydf_files(N_PER_CATEGORY)
    print(f"  ASVspoof bonafide: {len(asv_bonafide)}")
    print(f"  ASVspoof spoof:    {len(asv_spoof)}")
    print(f"  ReplayDF benign:   {len(rdf_benign)}")
    print(f"  ReplayDF spoof:    {len(rdf_spoof)}\n")

    results = {}
    file_paths = {}
    for name, files in [
        ('ASVspoof_bonafide', asv_bonafide),
        ('ASVspoof_spoof',    asv_spoof),
        ('ReplayDF_benign',   rdf_benign),
        ('ReplayDF_spoof',    rdf_spoof),
    ]:
        scores = []
        paths = []
        print(f"Scoring {name}...")
        for i, f in enumerate(files):
            try:
                scores.append(score(model, f))
                paths.append(str(f))
            except Exception as e:
                print(f"  skipped {f.name}: {e}")
            if (i+1) % 10 == 0:
                print(f"  {i+1}/{len(files)}")
        results[name] = np.array(scores)
        file_paths[name] = np.array(paths)

    # Report mean scores
    print("\n" + "="*60)
    print("Mean score (positive = more bonafide-like, negative = more spoof-like)")
    print("="*60)
    for name, s in results.items():
        print(f"  {name:22s}  mean={s.mean():+7.3f}  std={s.std():5.3f}  n={len(s)}")

    # EER: bonafide vs spoof WITHIN each condition (apples-to-apples)
    asv_eer = compute_eer(results['ASVspoof_bonafide'], results['ASVspoof_spoof'])
    rdf_eer = compute_eer(results['ReplayDF_benign'],   results['ReplayDF_spoof'])

    print("\n" + "="*60)
    print("Subset EER — bonafide vs spoof within matched acoustic conditions")
    print("="*60)
    print(f"  Clean ASVspoof LA:     EER = {asv_eer:5.2f}%   (Müller full eval: 4.7%)")
    print(f"  ReplayDF:              EER = {rdf_eer:5.2f}%   (Müller full eval: 18.2%)")
    print(f"  Degradation factor:    {rdf_eer/asv_eer:.1f}x")

    np.savez('subset_scores.npz', **{k: v for k, v in results.items()}, **{f'{k}_paths': v for k, v in file_paths.items()})
    print("\nScores saved to subset_scores.npz")

    plot_distributions(results, asv_eer, rdf_eer)

if __name__ == '__main__':
    main()
