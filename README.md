# When Replaying Fools the Detector
## Applying Grad-SAM to Explain False Positives in Audio Deepfake Detection Under Replay Attack Conditions

**Victor Toma | S4553020 | University of Groningen, Jantina Tammes School of Digital Society | 2026**

This repository contains the full experimental pipeline for the above Master's thesis. The study applies Grad-SAM (gradient self-attention map) attribution analysis to W2V2-AASIST, investigating why replay attacks cause the model to misclassify replayed TTS-generated deepfakes as genuine speech.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Data](#data)
- [Model Weights](#model-weights)
- [Pipeline: Step by Step](#pipeline-step-by-step)
- [Scripts Reference](#scripts-reference)
- [Results Files](#results-files)
- [Known Issues and Implementation Notes](#known-issues-and-implementation-notes)
- [Planned Extensions](#planned-extensions)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

---

## Overview

The pipeline proceeds in six stages:

1. **Baseline evaluation** — evaluate W2V2-AASIST on ASVspoof 2019 LA and ReplayDF to reproduce the EER degradation found by Müller et al. (2025) and identify false positive samples
2. **Grad-SAM attribution** — compute gradient self-attention maps for all FP and matched TN samples across all 24 W2V2 transformer layers
3. **Faithfulness validation** — validate attribution maps using occlusion consistency and randomisation tests
4. **Frequency attribution analysis** — test the hypothesis that FP samples show lower-frequency attribution using mel centroid, band energy, and waveform gradient saliency analyses
5. **Acoustic characterisation** — extract and compare 12 acoustic features from high-attribution segments of FP and TN samples
6. **Dereverberation validation** — apply spectral dereverberation to high-pitch-regularity FP samples and test whether removing reverberant periodicity causes reclassification

---

## Repository Structure

```
SSL_Anti-spoofing/
│
├── model.py                    # W2V2-AASIST model definition (from Tak et al. 2022)
├── subset_eval.py              # Stage 1: baseline evaluation, EER computation, FP identification
├── gradsam.py                  # Stage 2: Grad-SAM attribution computation
├── faithfulness_validation.py  # Stage 3: occlusion and randomisation faithfulness tests
├── saliency_analysis.py        # Stage 4: waveform gradient saliency and frequency attribution
├── gradsam_analysis.py         # Stage 4: mel centroid and band energy analysis, entropy plots
├── acoustic_analysis.py        # Stage 5: acoustic feature extraction and comparison
├── dereverberation_trial.py    # Stage 6: dereverberation validation experiment
├── results_summary.py          # Print all key statistics from saved results files
│
├── Pre_trained_models/
│   └── LA_model.pth            # Fine-tuned W2V2-AASIST checkpoint (not included, see below)
│
├── xlsr2_300m.pt               # XLS-R 300M pretrained weights (not included, see below)
│
└── *.npz / *.npy / *.png       # Results files and figures saved to project root
```

---

## Environment Setup

Tested on:
- Ubuntu 24.04 (WSL2 on Windows 11)
- Python 3.9
- PyTorch 1.13.1+cu117
- CUDA 12.7
- GPU: NVIDIA RTX 3070 Laptop (8GB VRAM)

### Create the conda environment

```bash
conda create -n SSL_Spoofing python=3.9
conda activate SSL_Spoofing
```

### Install PyTorch

```bash
pip install torch==1.13.1+cu117 torchaudio==0.13.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
```

### Install dependencies

```bash
# Critical version constraints — do not upgrade without testing
pip install "pip<24.1"
pip install "numpy<1.24"
pip install "protobuf<3.20"
pip install "cython<3.0"

# Core dependencies
pip install librosa soundfile scipy scikit-learn matplotlib
pip install tensorboard

# fairseq (required for W2V2 — must be installed after cython constraint)
pip install fairseq

# Dereverberation
pip install nara_wpe

# Notebook support
pip install jupyter ipykernel
python -m ipykernel install --user --name SSL_Spoofing
```

### Clone the base repository

```bash
git clone https://github.com/TakHemlata/SSL_Anti-spoofing.git
cd SSL_Anti-spoofing
```

---

## Data

### ASVspoof 2019 LA

Used for fine-tuning and baseline EER evaluation. Available on Kaggle:

```bash
pip install kaggle
kaggle datasets download -d awsaf49/asvpoof-2019-dataset
```

Expected path after extraction:
```
~/.cache/kagglehub/datasets/awsaf49/asvpoof-2019-dataset/versions/1/LA/LA/
```

### ReplayDF

The primary dataset for this study. Available on HuggingFace:

```
https://huggingface.co/datasets/mueller91/ReplayDF
```

Download via git-lfs:

```bash
sudo apt-get install git-lfs
git lfs install
git clone https://huggingface.co/datasets/mueller91/ReplayDF
```

The dataset comprises 109 speaker-microphone UIDs across diverse acoustic conditions. All 109 UIDs were used for the full dataset evaluation in this study.

Expected path after extraction:
```
~/replaydf/wav/[UID]/spoof/[tts_model]/[lang]/[hash].wav
~/replaydf/wav/[UID]/benign/[lang]/[hash].wav
~/replaydf/wav/[UID]/meta.csv
```

The `meta.csv` file in each UID directory links replayed recordings to their original MLAAD source files via the `original_file` column. Clean pre-replay TTS audio is not included in ReplayDF and must be obtained separately from MLAAD if needed for paired comparison analysis.

---

## Model Weights

### XLS-R 300M (pretrained W2V2 front-end)

```bash
wget https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
```

Place at: `~/projects/SSL_Anti-spoofing/xlsr2_300m.pt`

### LA_model.pth (fine-tuned W2V2-AASIST checkpoint)

The fine-tuned checkpoint is available from the SSL_Anti-spoofing repository as `best_SSL_model_LA.pth`:

```
https://github.com/TakHemlata/SSL_Anti-spoofing
```

Download from the Pre_trained_models folder in that repository and rename to `LA_model.pth`, or update the `CHECKPOINT` path in each script to match the filename you download. Place at:

```
~/projects/SSL_Anti-spoofing/Pre_trained_models/LA_model.pth
```

---

## Pipeline: Step by Step

### Stage 1 — Baseline evaluation

```bash
python subset_eval.py
```

Evaluates the model on the full ReplayDF dataset, computes EER, and identifies false positive samples. Saves `subset_scores.npz` and `gradcam_samples.npz`.

### Stage 2 — Grad-SAM attribution

```bash
python gradsam.py
```

Computes Grad-SAM attribution maps for all 273 FP and 273 matched TN samples across all 24 W2V2 transformer layers. Expected runtime: 2-4 hours on RTX 3070. Saves `gradsam_results.npz`.

**Implementation note:** fairseq's default fast path detaches attention weights from the computation graph. The script monkey-patches the dropout module forward method in each attention layer to capture `attn_probs` before they leave scope. `onnx_trace=True` is set on each attention module to force the slow path. This is required for gradient access and is the key implementation detail for Grad-SAM in this architecture.

### Stage 3 — Faithfulness validation

```bash
python faithfulness_validation.py
```

Expected outputs:
- Occlusion: 93/100 samples show score decrease, mean change -6.58, t=-12.667, p<0.001
- Randomisation: mean Spearman r=0.047, 94% of samples below |r|=0.30

### Stage 4 — Frequency attribution analysis

```bash
python gradsam_analysis.py
python saliency_analysis.py
```

All three frequency analyses return null results, falsifying the original hypothesis.

### Stage 5 — Acoustic characterisation

```bash
python acoustic_analysis.py
```

Primary findings: pitch regularity (p<0.001, r=0.227) and zero crossing rate (p<0.001, r=-0.188).

### Stage 6 — Dereverberation validation

```bash
python dereverberation_trial.py
```

Expected outputs:
- 20/20 samples show score decrease (100%)
- 13/20 classifications flip FP to TN (65%)
- Mean score change: -6.951, t=-6.178, p<0.001

### Print all results

```bash
python results_summary.py
```

---

## Scripts Reference

| Script | Input | Output | Description |
|---|---|---|---|
| `subset_eval.py` | ReplayDF wavs, ASVspoof wavs | `subset_scores.npz`, `gradcam_samples.npz`, `subset_eval_plot.png` | Baseline evaluation and FP identification |
| `gradsam.py` | FP/TN paths from `gradcam_samples.npz` | `gradsam_results.npz` | Grad-SAM attribution computation |
| `faithfulness_validation.py` | FP paths, model | `faithfulness_results.npz`, `faithfulness_validation.png` | Occlusion and randomisation validation |
| `gradsam_analysis.py` | `gradsam_results.npz` | `gradsam_analysis.png`, `gradsam_matched_pairs.png` | Entropy and frequency centroid analysis |
| `saliency_analysis.py` | FP/TN paths | `saliency_results.npz`, `saliency_analysis.png` | Waveform gradient saliency analysis |
| `acoustic_analysis.py` | FP/TN paths, `gradsam_results.npz` | `acoustic_analysis.npz`, `key_acoustic_findings.png`, `acoustic_features_violin.png` | Acoustic feature extraction and comparison |
| `dereverberation_trial.py` | `acoustic_analysis.npz`, `gradsam_results.npz` | `dereverberation_trial.npy` | Dereverberation causal validation |
| `results_summary.py` | All .npz files | stdout | Summary statistics for all results |

---

## Results Files

All results are saved as numpy `.npz` archives in the project root.

**subset_scores.npz**
- `ASVspoof_bonafide`, `ASVspoof_spoof`, `ReplayDF_benign`, `ReplayDF_spoof` — classification scores per condition (n=2000 each)

**gradcam_samples.npz**
- `fp_paths`, `fp_scores` — paths and scores for 273 FP samples
- `tn_paths`, `tn_scores` — paths and scores for 273 matched TN samples

**gradsam_results.npz**
- `fp_heatmaps`, `tn_heatmaps` — mel-projected attribution heatmaps (n, 80, T)
- `fp_layer_maps`, `tn_layer_maps` — per-layer attribution maps (n, 24, seq_len)
- `fp_primary_layers`, `tn_primary_layers` — primary layer index per sample

**faithfulness_results.npz**
- `score_changes` — bonafide score change after occlusion (n=100)
- `correlations` — Spearman r between trained and random model attributions (n=50)

**saliency_results.npz**
- `fp_saliencies`, `tn_saliencies` — mean frequency saliency profiles per sample

**acoustic_analysis.npz**
- `tn_features`, `fp_features` — acoustic feature arrays (n, 12)
- `feature_names` — ordered list of feature names
- `tn_concentrations`, `fp_concentrations` — attribution concentration per sample
- `tn_tts`, `fp_tts` — TTS model label per sample

---

## Known Issues and Implementation Notes

**fairseq gradient access**

The standard fairseq multi-head attention forward pass uses `F.multi_head_attention_forward` which detaches attention weights from the computation graph, making gradient computation impossible. The fix used here is:

1. Set `onnx_trace=True` on each attention module to force the slow path
2. Monkey-patch the `dropout_module.forward` method per layer as an instance method to capture `attn_probs` — the softmax output that is in the computation graph

This must be done per-instance to avoid affecting other layers. See `gradsam.py` for the full implementation.

**Memory requirements for WPE dereverberation**

WPE via `nara_wpe` requires a covariance matrix of shape (frames, frames) per frequency bin. For 4-second audio this amounts to approximately 98GB RAM, making it infeasible on a laptop. The dereverberation trial uses single-channel late reverberation spectral subtraction instead. WPE block processing on HPC is recommended for full dataset validation.

**numpy version constraint**

numpy >= 1.24 breaks fairseq compatibility. Pin to `numpy<1.24`.

**pip version constraint**

omegaconf (required by fairseq) has installation issues with pip >= 24.1. Pin to `pip<24.1`.

**PyTorch version**

Tested on PyTorch 1.13.1+cu117 with CUDA 12.7. Later PyTorch versions may work but have not been tested. fairseq has known compatibility issues with PyTorch >= 2.0.

---

## Planned Extensions

- **WPE dereverberation** — implement block-processing WPE to replicate the dereverberation validation without spectral subtraction artefacts
- **Four-group entropy comparison** — extend entropy analysis to include ASVspoof bonafide and spoof conditions
- **Controlled TTS/language stratification** — run acoustic feature analysis separately per TTS model and language
- **Paired comparison with MLAAD** — download clean pre-replay TTS source files from MLAAD for direct before/after replay attribution comparison

---

## Citation

If you use this code or build on this work, please cite:

```bibtex
@mastersthesis{toma2026replaydf,
  author  = {Victor Toma},
  title   = {When Replaying Fools the Detector: Applying Grad-SAM to Explain
             False Positives in Audio Deepfake Detection Under Replay Attack Conditions},
  school  = {University of Groningen},
  year    = {2026}
}
```

This work builds directly on:

```bibtex
@article{muller2025replaydf,
  title   = {Replay Attacks Against Audio Deepfake Detection},
  author  = {Nicolas M{\"u}ller and Piotr Kawa and Wei-Herng Choong and
             Adriana Stan and Aditya Tirumala Bukkapatnam and Karla Pizzi and
             Alexander Wagner and Philip Sperl},
  journal = {Interspeech 2025},
  year    = {2025}
}

@inproceedings{tak2022automatic,
  title     = {Automatic speaker verification spoofing and deepfake detection
               using wav2vec 2.0 and data augmentation},
  author    = {Tak, Hemlata and Todisco, Massimiliano and Wang, Xin and
               Jung, Jee-weon and Yamagishi, Junichi and Evans, Nicholas},
  booktitle = {Proceedings of Odyssey 2022},
  pages     = {112--119},
  year      = {2022}
}

@inproceedings{barkan2021gradsam,
  title     = {Grad-{SAM}: Explaining transformers via gradient self-attention maps},
  author    = {Barkan, Oren and Hauon, Elad and Caciularu, Avi and Katz, Ori and
               Malkiel, Ido and Armstrong, Omri and Koenigstein, Noam},
  booktitle = {Proceedings of the 30th ACM International Conference on
               Information \& Knowledge Management},
  pages     = {2882--2887},
  year      = {2021}
}
```

---

## Acknowledgements

Model architecture and base training code from [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing). XLS-R pretrained weights from Meta Research. ReplayDF dataset from Müller et al. (2025) available at [huggingface.co/datasets/mueller91/ReplayDF](https://huggingface.co/datasets/mueller91/ReplayDF). ASVspoof 2019 dataset from the ASVspoof Consortium.
