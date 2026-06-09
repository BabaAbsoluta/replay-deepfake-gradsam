
"""
Controlled paired Grad-SAM comparison.
Same original TTS content, different room/microphone setups.
One recording fooled the model (FP), one was correctly caught (TN).
Direct comparison shows what replay does to model attention on identical content.
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
from model import Model

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT = "Pre_trained_models/LA_model.pth"
TARGET_LEN = 64600
SR         = 16000
N_MELS     = 80
NUM_LAYERS = 24

# Our 4 controlled pairs: (original_name, FP_path, TN_path, tts, lang)
PAIRS = [
    (
        "ferien_vom_ich_007_f000232",
        "/home/vic/replaydf/wav/0af776b43107/spoof/vits/de/807303be58a4.wav",
        "/home/vic/replaydf/wav/7a138d4031ea/spoof/vits/de/807303be58a4.wav",
        "vits", "de"
    ),
    (
        "emerald_city_of_oz_21_f000060",
        "/home/vic/replaydf/wav/e9f8427e4653/spoof/xtts_v1.1/en/bfbb55bbf22c.wav",
        "/home/vic/replaydf/wav/87f6f9a9ca86/spoof/xtts_v1.1/en/bfbb55bbf22c.wav",
        "xtts_v1.1", "en"
    ),
    (
        "lalka_1_05_f000136",
        "/home/vic/replaydf/wav/c39b2a0fbef0/spoof/xtts_v2/pl/3f082ede72ae.wav",
        "/home/vic/replaydf/wav/0af776b43107/spoof/xtts_v2/pl/3f082ede72ae.wav",
        "xtts_v2", "pl"
    ),
    (
        "el19demarzoyel2demayo",
        "/home/vic/replaydf/wav/0af776b43107/spoof/vits/es/5970325c7f78.wav",
        "/home/vic/replaydf/wav/d154dc243923/spoof/vits/es/5970325c7f78.wav",
        "vits", "es"
    ),
]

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

def audio_to_mel(audio_np):
    mel = librosa.feature.melspectrogram(
        y=audio_np, sr=SR, n_mels=N_MELS,
        n_fft=512, hop_length=160, win_length=400)
    return librosa.power_to_db(mel, ref=np.max)

import types

def load_and_patch_model():
    args = argparse.Namespace()
    model = Model(args, DEVICE).to(DEVICE)
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)

    attn_probs = {}
    original_forwards = {}
    ssl_model = model.ssl_model.model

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

    return model, attn_probs

def compute_gradsam(model, attn_probs, audio_np):
    model.train()
    attn_probs.clear()
    x = torch.from_numpy(audio_np).unsqueeze(0).to(DEVICE)
    out = model(x)
    logits = out.detach().cpu().numpy()[0]
    score = float(logits[1] - logits[0])

    bonafide_score = out[0, 1]
    seq_len = list(attn_probs.values())[0].shape[-1] if attn_probs else 201
    layer_maps = np.zeros((NUM_LAYERS, seq_len))

    for layer_idx, attn_p in attn_probs.items():
        try:
            grad = torch.autograd.grad(
                bonafide_score, attn_p,
                retain_graph=True, allow_unused=True,
                create_graph=False)[0]
        except Exception:
            continue
        if grad is None:
            continue
        attn_np = attn_p.detach().cpu()
        grad_np = grad.detach().cpu()
        gradsam = F.relu(attn_np * grad_np)
        gradsam = gradsam.mean(dim=0)
        gradsam = gradsam.sum(dim=-1).numpy()
        if gradsam.max() > 0:
            gradsam = gradsam / gradsam.max()
        layer_maps[layer_idx] = gradsam

    # Primary layer
    entropies = []
    for i in range(NUM_LAYERS):
        lmap = layer_maps[i]
        n = lmap / (lmap.sum() + 1e-8)
        entropies.append(-np.sum(n * np.log(n + 1e-8)))
    primary = int(np.argmin(entropies))
    mean_entropy = float(np.mean(entropies))

    # Project to mel space
    mel = audio_to_mel(audio_np)
    mel_frames = mel.shape[1]
    attribution = layer_maps[primary]
    upsampled = np.interp(
        np.linspace(0, len(attribution)-1, mel_frames),
        np.arange(len(attribution)), attribution)
    mel_norm = mel - mel.min()
    if mel_norm.max() > 0:
        mel_norm = mel_norm / mel_norm.max()
    heatmap = mel_norm * upsampled[np.newaxis, :]

    return heatmap, layer_maps, mean_entropy, score, mel

def main():
    print(f"Device: {DEVICE}")
    model, attn_probs = load_and_patch_model()
    print("Model loaded.")

    n_pairs = len(PAIRS)
    fig, axes = plt.subplots(n_pairs * 2, 4, figsize=(18, 5 * n_pairs * 2))
    fig.suptitle(
        "Controlled Paired Comparison: Same TTS Content, Different Room/Mic\n"
        "FP = fooled model  |  TN = model correctly caught spoof\n"
        "Only difference between each pair: replay room and microphone",
        fontsize=12)

    for pair_idx, (name, fp_path, tn_path, tts, lang) in enumerate(PAIRS):
        print(f"\nProcessing pair {pair_idx+1}: {name} ({tts}, {lang})")

        for row_offset, (path, label, color) in enumerate([
            (fp_path, "FALSE POSITIVE", "#C62828"),
            (tn_path, "TRUE NEGATIVE",  "#2E7D32"),
        ]):
            row = pair_idx * 2 + row_offset
            audio = load_audio(path)
            heatmap, layer_maps, mean_ent, score, mel = compute_gradsam(
                model, attn_probs, audio)

            uid = Path(path).parts[-4]
            print(f"  {label}: score={score:+.2f}, entropy={mean_ent:.3f}, "
                  f"uid={uid}")

            # Panel 1: Mel spectrogram
            ax = axes[row, 0]
            ax.imshow(mel, aspect="auto", origin="lower", cmap="magma")
            ax.set_title(f"{label} ({tts}, {lang})\n"
                         f"Mel Spectrogram\nUID: {uid[:8]}",
                         fontsize=8, color=color)
            ax.set_ylabel("Mel bin")
            ax.set_xlabel("Time frame")

            # Panel 2: Grad-SAM heatmap
            ax = axes[row, 1]
            im = ax.imshow(heatmap, aspect="auto", origin="lower", cmap="hot")
            ax.set_title(f"Grad-SAM Heatmap\n"
                         f"Entropy={mean_ent:.3f}, Score={score:+.2f}",
                         fontsize=8, color=color)
            ax.set_ylabel("Mel bin")
            ax.set_xlabel("Time frame")
            plt.colorbar(im, ax=ax)

            # Panel 3: Per-layer entropy
            ax = axes[row, 2]
            layer_ents = []
            for l in range(NUM_LAYERS):
                lmap = layer_maps[l]
                n = lmap / (lmap.sum() + 1e-8)
                layer_ents.append(-np.sum(n * np.log(n + 1e-8)))
            ax.plot(range(NUM_LAYERS), layer_ents,
                    color=color, linewidth=2, marker="o", markersize=3)
            ax.axhline(mean_ent, color=color, linestyle="--",
                       alpha=0.5, linewidth=1)
            ax.set_title("Per-Layer Entropy\n(higher = more diffuse)",
                         fontsize=8)
            ax.set_xlabel("Transformer layer")
            ax.set_ylabel("Entropy")
            ax.set_ylim(3.8, 5.5)
            ax.set_xticks(range(0, NUM_LAYERS, 4))
            ax.grid(alpha=0.3)

            # Panel 4: Attribution profile (primary layer)
            ax = axes[row, 3]
            entropies = []
            for l in range(NUM_LAYERS):
                lmap = layer_maps[l]
                n = lmap / (lmap.sum() + 1e-8)
                entropies.append(-np.sum(n * np.log(n + 1e-8)))
            primary = int(np.argmin(entropies))
            attribution = layer_maps[primary]
            time_axis = np.arange(len(attribution)) * 20  # ms
            ax.fill_between(time_axis, attribution,
                            alpha=0.7, color=color)
            ax.plot(time_axis, attribution, color=color, linewidth=1)
            ax.set_title(f"Primary Layer Attribution\n"
                         f"(Layer {primary}, time domain)",
                         fontsize=8)
            ax.set_xlabel("Time (ms)")
            ax.set_ylabel("Attribution")
            ax.grid(alpha=0.3)

        # Draw separator between pairs
        if pair_idx < n_pairs - 1:
            bottom_row = pair_idx * 2 + 1
            for col in range(4):
                for spine in axes[bottom_row, col].spines.values():
                    if spine.spine_type == "bottom":
                        spine.set_linewidth(3)
                        spine.set_color("gray")

    plt.tight_layout()
    plt.savefig("paired_comparison.png", dpi=150, bbox_inches="tight")
    print("\nSaved paired_comparison.png")
    print("Done.")

if __name__ == "__main__":
    main()
