import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import glob
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import SemiconductorTestDataset
from src.models.s_nafnet import SNAFNetSR
from src.models.restormer import RestormerSEM
from src.models.fft_net import FFTNetSR
from src.models.ensemble import ModelEnsemble, TestTimeAugmentation

def main():
    parser = argparse.ArgumentParser(description="Semiconductor Test Prediction Generator")
    parser.add_argument('--test_dir', type=str, default='data/test/NoisyLR')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--output_dir', type=str, default='submission/predictions')
    parser.add_argument('--use_tta', action='store_true', default=True)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"=== Generating Predictions on {device.upper()} (TTA={args.use_tta}) ===")

    # Discover and load all available best models
    models = []
    
    # 1. S-NAFNet
    snaf_path = os.path.join(args.checkpoint_dir, 's_nafnet', 'best_model.pth')
    if os.path.exists(snaf_path):
        try:
            ckpt = torch.load(snaf_path, map_location=device)
            state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
            # detect width from intro conv
            intro_weight = state_dict.get('intro.weight', None)
            width = intro_weight.shape[0] if intro_weight is not None else 36
            m = SNAFNetSR(width=width).to(device)
            m.load_state_dict(state_dict, strict=False)
            m.eval()
            models.append(m)
            print(f"Loaded S-NAFNet checkpoint (width={width}).")
        except Exception as e:
            print(f"Warning loading S-NAFNet: {e}")

    # 2. Restormer
    rest_path = os.path.join(args.checkpoint_dir, 'restormer', 'best_model.pth')
    if os.path.exists(rest_path):
        try:
            ckpt = torch.load(rest_path, map_location=device)
            state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
            m = RestormerSEM().to(device)
            m.load_state_dict(state_dict, strict=False)
            m.eval()
            models.append(m)
            print("Loaded Restormer-SEM checkpoint.")
        except Exception as e:
            print(f"Warning loading Restormer: {e}")

    # 3. FFT-Net
    fft_path = os.path.join(args.checkpoint_dir, 'fft_net', 'best_model.pth')
    if os.path.exists(fft_path):
        try:
            ckpt = torch.load(fft_path, map_location=device)
            state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
            m = FFTNetSR().to(device)
            m.load_state_dict(state_dict, strict=False)
            m.eval()
            models.append(m)
            print("Loaded FFT-Net checkpoint.")
        except Exception as e:
            print(f"Warning loading FFT-Net: {e}")

    if not models:
        raise RuntimeError("No model checkpoints found in checkpoints/! Train models first.")

    # Create Ensemble with Bayes-Optimal Weights if available
    weights = None
    opt_weights_path = 'results/optimal_ensemble_weights.json'
    if os.path.exists(opt_weights_path):
        try:
            import json
            with open(opt_weights_path, 'r') as f:
                w_data = json.load(f)
                w_dict = w_data.get('weights', {})
                w_list = [w_dict.get('S-NAFNet', 0.10), w_dict.get('Restormer-SEM', 0.90), w_dict.get('FFT-Net', 0.00)]
                if len(models) == 3:
                    weights = [w / sum(w_list) if sum(w_list) > 0 else 1/3 for w in w_list]
                elif len(models) == 2:
                    w2 = w_list[:2]
                    weights = [w / sum(w2) if sum(w2) > 0 else 1/2 for w in w2]
                print(f"Loaded Bayes-Optimal Ensemble Weights: {weights}")
        except Exception as e:
            print(f"Using default equal ensemble weights ({e})")

    ensemble = ModelEnsemble(models, weights=weights, use_tta=args.use_tta).to(device)
    ensemble.eval()

    test_dataset = SemiconductorTestDataset(test_dir=args.test_dir)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)

    print(f"Running inference on {len(test_dataset)} test samples...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
            noisy = batch['noisy'].to(device)
            filenames = batch['filename']

            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                preds = ensemble(noisy)

            preds_np = preds.cpu().numpy() # (B, 1, 256, 256)
            for i, fname in enumerate(filenames):
                pred_img = preds_np[i, 0].astype(np.float32) # (256, 256)
                save_path = os.path.join(args.output_dir, fname)
                np.save(save_path, pred_img)

    print(f"=== Saved {len(test_dataset)} predictions to {args.output_dir} ===")

if __name__ == '__main__':
    main()
