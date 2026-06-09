import numpy as np
from scipy import stats
import librosa

print("=== SUBSET EVAL ===")
data = np.load("subset_scores.npz", allow_pickle=True)
for key in ["ASVspoof_bonafide","ASVspoof_spoof","ReplayDF_benign","ReplayDF_spoof"]:
    if key in data:
        s = data[key]
        print(f"{key}: mean={s.mean():+.3f}, std={s.std():.3f}, n={len(s)}")

print("\n=== GRADSAM ===")
data = np.load("gradsam_results.npz", allow_pickle=True)
fp_lmaps = data["fp_layer_maps"]
tn_lmaps = data["tn_layer_maps"]
fp_primary = data["fp_primary_layers"]
tn_primary = data["tn_primary_layers"]
print(f"FP n={len(fp_primary)}, TN n={len(tn_primary)}")
print(f"FP mean primary layer={fp_primary.mean():.1f}, TN={tn_primary.mean():.1f}")
NUM_LAYERS=24
def ent(lmaps):
    out=np.zeros((len(lmaps),NUM_LAYERS))
    for s,lm in enumerate(lmaps):
        for l in range(NUM_LAYERS):
            n=lm[l]/(lm[l].sum()+1e-8)
            out[s,l]=-np.sum(n*np.log(n+1e-8))
    return out
fpe=ent(fp_lmaps); tne=ent(tn_lmaps)
print(f"FP mean entropy={fpe.mean():.3f}, TN={tne.mean():.3f}")
_,p=stats.mannwhitneyu(fpe.mean(axis=1),tne.mean(axis=1),alternative="two-sided")
print(f"Overall p={p:.4f}")
sig=sum(1 for l in range(NUM_LAYERS) if stats.mannwhitneyu(fpe[:,l],tne[:,l],alternative="two-sided")[1]<0.05)
print(f"Significant layers: {sig}/24")

print("\n=== FAITHFULNESS ===")
data=np.load("faithfulness_results.npz",allow_pickle=True)
sc=data["score_changes"]; corr=data["correlations"]
print(f"Occlusion: mean={sc.mean():.3f}, std={sc.std():.3f}, n={len(sc)}")
print(f"Score decreased: {(sc<0).sum()}/{len(sc)} ({(sc<0).mean()*100:.1f}%)")
t,p=stats.ttest_1samp(sc,0)
print(f"t={t:.3f}, p={p:.4f}")
print(f"Randomisation: mean_corr={corr.mean():.3f}, |r|<0.3: {(np.abs(corr)<0.3).mean()*100:.1f}%")

print("\n=== SALIENCY ===")
data=np.load("saliency_results.npz",allow_pickle=True)
fp_sal=data["fp_saliencies"]; tn_sal=data["tn_saliencies"]
freqs=librosa.fft_frequencies(sr=16000,n_fft=1024)
fpc=np.array([np.dot(freqs,s)/(s.sum()+1e-8) for s in fp_sal])
tnc=np.array([np.dot(freqs,s)/(s.sum()+1e-8) for s in tn_sal])
_,p=stats.mannwhitneyu(fpc,tnc,alternative="two-sided")
print(f"FP centroid={fpc.mean():.1f}Hz, TN={tnc.mean():.1f}Hz, p={p:.4f}")

print("\n=== ACOUSTIC ===")
data=np.load("acoustic_analysis.npz",allow_pickle=True)
tn_arr=data["tn_features"]; fp_arr=data["fp_features"]
fn=list(data["feature_names"])
for feat in ["pitch_regularity","zero_crossing_rate"]:
    j=fn.index(feat)
    tnv=tn_arr[:,j]; fpv=fp_arr[:,j]
    st,p=stats.mannwhitneyu(tnv,fpv,alternative="two-sided")
    r=1-(2*st)/(len(tnv)*len(fpv))
    print(f"{feat}: TN={tnv.mean():.3f}, FP={fpv.mean():.3f}, p={p:.4f}, r={r:.3f}")
