import torch
import argparse
from model import Model

# Check CUDA
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Load model architecture
args = argparse.Namespace()
print("\nInstantiating model (this loads XLS-R 300M)...")
model = Model(args, device)
model = model.to(device)
print("Architecture loaded.")

# Load fine-tuned weights
print("\nLoading fine-tuned W2V2-AASIST checkpoint...")
checkpoint = torch.load('Pre_trained_models/LA_model.pth', map_location=device)

# The checkpoint might be wrapped in a dict or be the state_dict directly
if isinstance(checkpoint, dict) and 'model' in checkpoint:
    state_dict = checkpoint['model']
else:
    state_dict = checkpoint

missing, unexpected = model.load_state_dict(state_dict, strict=False)
print(f"Missing keys: {len(missing)}")
print(f"Unexpected keys: {len(unexpected)}")
if len(missing) > 0 and len(missing) < 20:
    print(f"  Missing: {missing}")

# Dummy forward pass
print("\nRunning dummy forward pass (4 seconds of random audio at 16 kHz)...")
model.eval()
dummy_audio = torch.randn(1, 64600).to(device)
with torch.no_grad():
    output = model(dummy_audio)
print(f"Output shape: {output.shape}")
print(f"Output values: {output}")
print(f"\nInterpretation: two logits per sample.")
print(f"  Column 0 = spoof score,  Column 1 = bonafide score (in Tak's code).")
print(f"  For random noise, values don't mean anything — just that the pipeline ran.")

print("\n✅ SANITY CHECK PASSED" if output.shape == torch.Size([1, 2]) else "\n❌ Unexpected output shape")
