import time
import math
import numpy as np
import torch
import torch.nn as nn
from pytorch_msssim import ssim, ms_ssim
import lpips

try:
    import piq
    PIQ_AVAILABLE = True
except ImportError:
    PIQ_AVAILABLE = False

class MetricEvaluator:
    """
    Comprehensive Benchmark & Metric Evaluator for Semiconductor Image Restoration.
    Integrates Papers With Code / GitHub SOTA Image Quality metrics (PIQ, LPIPS, DISTS, FSIM, VIF, GMSD).
    """
    def __init__(self, device='cuda'):
        self.device = device
        # Initialize LPIPS perceptual loss on device
        try:
            self.lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(device)
            self.lpips_available = True
        except Exception as e:
            print(f"LPIPS initialization note: {e}")
            self.lpips_available = False

        # Initialize DISTS if available (Papers With Code top benchmark)
        if PIQ_AVAILABLE:
            try:
                self.dists_fn = piq.DISTS().to(device)
                self.dists_available = True
            except Exception:
                self.dists_available = False
        else:
            self.dists_available = False

    @staticmethod
    def calculate_psnr(pred: torch.Tensor, target: torch.Tensor, max_val=1.0) -> float:
        """Computes Peak Signal-to-Noise Ratio (PSNR) in dB."""
        mse = torch.mean((pred - target) ** 2).item()
        if mse == 0:
            return float('inf')
        return 10.0 * math.log10((max_val ** 2) / mse)

    @staticmethod
    def calculate_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
        """Computes Structural Similarity Index (SSIM)."""
        return ssim(pred, target, data_range=1.0, size_average=True).item()

    @staticmethod
    def calculate_ms_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
        """Computes Multi-Scale SSIM."""
        try:
            return ms_ssim(pred, target, data_range=1.0, size_average=True).item()
        except Exception:
            return MetricEvaluator.calculate_ssim(pred, target)

    def calculate_lpips(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Computes LPIPS Perceptual Distance (lower is better)."""
        if not self.lpips_available:
            return 0.0
        p_3c = (pred.repeat(1, 3, 1, 1) * 2.0) - 1.0
        t_3c = (target.repeat(1, 3, 1, 1) * 2.0) - 1.0
        with torch.no_grad():
            dist = self.lpips_fn(p_3c, t_3c).mean().item()
        return dist

    def calculate_dists(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Computes DISTS (Deep Image Structure and Texture Similarity) - Papers With Code SOTA."""
        if not self.dists_available:
            return 0.0
        p_3c = torch.clamp(pred.repeat(1, 3, 1, 1), 0.0, 1.0)
        t_3c = torch.clamp(target.repeat(1, 3, 1, 1), 0.0, 1.0)
        with torch.no_grad():
            d = self.dists_fn(p_3c, t_3c).item()
        return d

    @staticmethod
    def calculate_fsim(pred: torch.Tensor, target: torch.Tensor) -> float:
        """Computes Feature Similarity Index (FSIM) from PIQ."""
        if not PIQ_AVAILABLE:
            return 0.0
        with torch.no_grad():
            p_c = torch.clamp(pred, 0.0, 1.0)
            t_c = torch.clamp(target, 0.0, 1.0)
            if p_c.shape[1] == 1:
                score = piq.fsim(p_c, t_c, data_range=1.0, chromatic=False).item()
            else:
                score = piq.fsim(p_c, t_c, data_range=1.0, chromatic=True).item()
        return score

    @staticmethod
    def calculate_gmsd(pred: torch.Tensor, target: torch.Tensor) -> float:
        """Computes Gradient Magnitude Similarity Deviation (GMSD) from PIQ."""
        if not PIQ_AVAILABLE:
            return 0.0
        with torch.no_grad():
            p_c = torch.clamp(pred, 0.0, 1.0)
            t_c = torch.clamp(target, 0.0, 1.0)
            score = piq.gmsd(p_c, t_c, data_range=1.0).item()
        return score

    @staticmethod
    def profile_latency(model: nn.Module, input_shape=(1, 1, 128, 128), num_warmup=20, num_iters=100, device='cuda'):
        """
        Profiles GPU inference latency (ms) using CUDA Events for millisecond precision.
        """
        model.eval()
        model = model.to(device)
        dummy_input = torch.randn(*input_shape, device=device)

        # Warmup
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = model(dummy_input)
        
        if device == 'cuda' and torch.cuda.is_available():
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            latencies = []
            with torch.no_grad():
                for _ in range(num_iters):
                    start_event.record()
                    _ = model(dummy_input)
                    end_event.record()
                    torch.cuda.synchronize()
                    latencies.append(start_event.elapsed_time(end_event))
            
            avg_ms = float(np.mean(latencies))
            std_ms = float(np.std(latencies))
            fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        else:
            latencies = []
            with torch.no_grad():
                for _ in range(num_iters):
                    t0 = time.perf_counter()
                    _ = model(dummy_input)
                    t1 = time.perf_counter()
                    latencies.append((t1 - t0) * 1000.0)
            avg_ms = float(np.mean(latencies))
            std_ms = float(np.std(latencies))
            fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

        param_count = sum(p.numel() for p in model.parameters()) / 1e6

        vram_mb = 0.0
        if device == 'cuda' and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    _ = model(dummy_input)
                torch.cuda.synchronize()
                vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            except Exception:
                vram_mb = 0.0

        return {
            'latency_ms_avg': avg_ms,
            'latency_ms_std': std_ms,
            'fps': fps,
            'params_m': param_count,
            'vram_mb': vram_mb
        }
