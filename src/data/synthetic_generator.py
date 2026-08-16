"""
Physics-Informed Synthetic Semiconductor Generator.
Module: src/data/synthetic_generator.py
Author: worker_m1_1
Project: KLA Semiconductor Image Restoration Challenge 2026

Generates authentic 256x256 wafer morphology across 4 classes:
1. Line-Space Gratings with 1D Palasantzas PSD LER/LWR synthesis
2. Contact Hole & Via Arrays (Square/Hexagonal/Isolated with radial Fourier roughness)
3. FinFET / GAA 3D Nano-Channels (Orthogonal fin-gate grid + 4-tier contrast + resist dissolution)
4. SRAM 6T Memory Bitcells (Cross-coupled inverters, jogs, pullbacks, contact pads)
Includes SE Edge Blooming contrast modeling and 400-sample OOD dataset exporter.
"""

import os
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.ndimage as ndimage
import torch


@dataclass
class LineSpaceConfig:
    pitch: float = 32.0          # Pitch in pixels [16, 64]
    cd: float = 16.0             # Line width in pixels [6, 36]
    orientation_deg: float = 0.0 # Orientation angle in degrees [0, 180)
    sigma_ler: float = 1.5       # RMS LER amplitude in pixels [0.5, 3.5]
    xi: float = 15.0             # Correlation length in pixels [5.0, 35.0]
    alpha: float = 0.7           # Hurst exponent [0.3, 0.9]
    bloom_kappa: float = 0.35    # SE edge blooming factor [0.2, 0.6]


@dataclass
class ContactArrayConfig:
    pattern_type: str = "hexagonal"  # 'square', 'hexagonal', 'isolated'
    pitch: float = 32.0              # Grid pitch in pixels [16, 64]
    radius: float = 7.0              # Nominal radius in pixels [4.0, 14.0]
    radius_jitter_std: float = 0.5   # Radius variation std [0.2, 1.0]
    pos_jitter_std: float = 0.6      # Center position jitter std [0.2, 1.2]
    max_eccentricity: float = 0.25   # Max ellipticity [0.0, 0.4]
    edge_roughness_std: float = 0.06 # Radial boundary roughness [0.03, 0.10]
    num_isolated: int = 5            # Number of contacts if isolated [1, 8]
    bloom_kappa: float = 0.35        # SE edge blooming factor [0.2, 0.6]


@dataclass
class FinFETConfig:
    fin_pitch: float = 32.0      # Fin pitch in pixels [18, 48]
    fin_width: float = 10.0      # Fin width in pixels [6, 16]
    gate_pitch: float = 64.0     # Gate pitch in pixels [40, 96]
    gate_width: float = 20.0     # Gate width in pixels [12, 32]
    i_sub: float = 0.10          # Substrate baseline contrast [0.05, 0.15]
    i_fin: float = 0.50          # Exposed fin contrast [0.45, 0.60]
    i_gate: float = 0.85         # Gate on trench contrast [0.80, 0.92]
    i_channel: float = 1.00      # Gate-over-fin peak contrast [0.95, 1.00]
    diff_sigma: float = 1.8      # Lithographic proximity blur sigma [1.2, 4.0]
    resist_gamma: float = 16.0   # Resist dissolution contrast slope [12, 30]
    resist_thresh: float = 0.45  # Dissolution threshold dose [0.40, 0.55]
    bloom_kappa: float = 0.35    # SE edge blooming factor [0.2, 0.6]


@dataclass
class SRAMConfig:
    cell_w: int = 64             # Bitcell unit width in pixels [48, 80]
    cell_h: int = 128            # Bitcell unit height in pixels [96, 160]
    active_width: int = 14       # Active diffusion track width [10, 22]
    gate_width: int = 10         # Polysilicon gate line width [8, 16]
    end_pullback_gap: int = 12   # End-to-end gate pullback gap [8, 18]
    diff_sigma: float = 2.0      # Lithographic proximity blur sigma [1.5, 3.5]
    resist_gamma: float = 18.0   # Resist dissolution contrast slope [12, 30]
    resist_thresh: float = 0.40  # Dissolution threshold dose [0.35, 0.50]
    bloom_kappa: float = 0.40    # SE edge blooming factor [0.2, 0.6]


class SemiconductorSyntheticGenerator:
    """
    Physics-informed generator for semiconductor wafer inspection morphology.
    """
    def __init__(self, size: int = 256):
        self.size = size

    @staticmethod
    def synthesize_palasantzas_ler(
        length: int = 256,
        sigma_ler: float = 1.5,
        xi: float = 15.0,
        alpha: float = 0.7,
        rng: Optional[np.random.RandomState] = None
    ) -> np.ndarray:
        """
        Synthesize 1D Line Edge Roughness profile via Palasantzas PSD model.
        S(f) = (2 * sigma_ler^2 * xi) / (1 + (2*pi*f*xi)^2)^((1 + 2*alpha)/2)
        """
        if rng is None:
            rng = np.random.RandomState()
            
        freqs = np.fft.rfftfreq(length)
        denom = (1.0 + (2.0 * np.pi * freqs * xi) ** 2) ** ((1.0 + 2.0 * alpha) / 2.0)
        psd = (2.0 * (sigma_ler ** 2) * xi) / denom
        psd[0] = 0.0  # Zero DC frequency shift
        
        phases = rng.uniform(0, 2.0 * np.pi, len(freqs))
        spec = np.sqrt(psd * length / 2.0) * np.exp(1j * phases)
        profile = np.fft.irfft(spec, n=length)
        
        # Exact standard deviation calibration
        current_std = np.std(profile)
        if current_std > 1e-8:
            profile = profile * (sigma_ler / current_std)
        return profile.astype(np.float32)

    @staticmethod
    def apply_edge_blooming(img: np.ndarray, kappa: float = 0.35) -> np.ndarray:
        """
        Apply Secondary Electron (SE) edge blooming contrast enhancement.
        X_SEM = clamp(X + kappa * ||grad(X)||_2, 0.0, 1.0)
        """
        if kappa <= 0:
            return np.clip(img, 0.0, 1.0).astype(np.float32)
            
        gx = ndimage.sobel(img, axis=1) / 8.0
        gy = ndimage.sobel(img, axis=0) / 8.0
        grad_mag = np.sqrt(gx * gx + gy * gy + 1e-8)
        bloomed = img + kappa * grad_mag
        return np.clip(bloomed, 0.0, 1.0).astype(np.float32)

    def generate_line_space(
        self,
        config: Optional[LineSpaceConfig] = None,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generates 256x256 Line-Space Grating layout with Palasantzas LER/LWR roughness.
        """
        rng = np.random.RandomState(seed)
        if config is None:
            config = LineSpaceConfig(
                pitch=rng.uniform(16.0, 64.0),
                cd=rng.uniform(8.0, 32.0),
                orientation_deg=rng.uniform(0.0, 180.0),
                sigma_ler=rng.uniform(0.8, 3.0),
                xi=rng.uniform(8.0, 30.0),
                alpha=rng.uniform(0.4, 0.85),
                bloom_kappa=rng.uniform(0.25, 0.50)
            )
            config.cd = min(config.cd, config.pitch * 0.75)

        H, W = self.size, self.size
        theta_rad = np.deg2rad(config.orientation_deg)
        cos_t, sin_t = np.cos(theta_rad), np.sin(theta_rad)
        
        y_grid, x_grid = np.mgrid[:H, :W]
        # Rotated coordinates: u normal to line, v along line tangent
        u = (x_grid - W / 2.0) * cos_t + (y_grid - H / 2.0) * sin_t
        v = -(x_grid - W / 2.0) * sin_t + (y_grid - H / 2.0) * cos_t
        
        # Synthesize independent LER profiles for left and right edges
        ler_left = self.synthesize_palasantzas_ler(H, config.sigma_ler, config.xi, config.alpha, rng)
        ler_right = self.synthesize_palasantzas_ler(H, config.sigma_ler, config.xi, config.alpha, rng)
        
        # Periodic grating wave
        u_mod = (u + config.pitch * 1000.0) % config.pitch - (config.pitch / 2.0)
        
        v_idx = np.clip(np.round(v + H / 2.0).astype(int), 0, H - 1)
        r_l = ler_left[v_idx]
        r_r = ler_right[v_idx]
        
        # Signed distance to line edges
        d_left = u_mod - (-config.cd / 2.0 + r_l)
        d_right = (config.cd / 2.0 + r_r) - u_mod
        d_line = np.minimum(d_left, d_right)
        
        # Anti-aliasing sigmoid
        img = 1.0 / (1.0 + np.exp(-d_line / 0.75))
        img = self.apply_edge_blooming(img, config.bloom_kappa)
        
        meta = {
            "class": "line_space",
            "pitch": float(config.pitch),
            "cd": float(config.cd),
            "orientation_deg": float(config.orientation_deg),
            "sigma_ler": float(config.sigma_ler),
            "xi": float(config.xi),
            "alpha": float(config.alpha),
            "bloom_kappa": float(config.bloom_kappa),
            "seed": seed
        }
        return img.astype(np.float32), meta

    def generate_contact_array(
        self,
        config: Optional[ContactArrayConfig] = None,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generates 256x256 Contact Hole & Via Arrays (Square, Hexagonal, or Isolated).
        """
        rng = np.random.RandomState(seed)
        if config is None:
            p_type = rng.choice(["hexagonal", "square", "isolated"])
            config = ContactArrayConfig(
                pattern_type=p_type,
                pitch=rng.uniform(20.0, 56.0),
                radius=rng.uniform(5.0, 12.0),
                radius_jitter_std=rng.uniform(0.3, 0.8),
                pos_jitter_std=rng.uniform(0.3, 0.9),
                max_eccentricity=rng.uniform(0.05, 0.30),
                edge_roughness_std=rng.uniform(0.04, 0.08),
                num_isolated=rng.randint(2, 7),
                bloom_kappa=rng.uniform(0.25, 0.50)
            )

        H, W = self.size, self.size
        img = np.zeros((H, W), dtype=np.float32)
        y_coords, x_coords = np.ogrid[:H, :W]
        
        centers = []
        if config.pattern_type == "square":
            p = max(16, int(config.pitch))
            for y_c in range(p // 2, H, p):
                for x_c in range(p // 2, W, p):
                    centers.append((float(x_c), float(y_c)))
        elif config.pattern_type == "hexagonal":
            p_x = max(16.0, config.pitch)
            p_y = p_x * np.sqrt(3) / 2.0
            row = 0
            y_c = p_y / 2.0
            while y_c < H:
                shift = (row % 2) * (p_x / 2.0)
                x_c = p_x / 2.0 + shift
                while x_c < W:
                    centers.append((float(x_c), float(y_c)))
                    x_c += p_x
                y_c += p_y
                row += 1
        else:  # isolated
            for _ in range(config.num_isolated):
                centers.append((rng.uniform(20, W - 20), rng.uniform(20, H - 20)))

        for (cx, cy) in centers:
            cx += rng.normal(0, config.pos_jitter_std)
            cy += rng.normal(0, config.pos_jitter_std)
            r = max(2.0, config.radius + rng.normal(0, config.radius_jitter_std))
            ecc = rng.uniform(0.0, config.max_eccentricity)
            phi = rng.uniform(0, np.pi)
            
            dx = x_coords - cx
            dy = y_coords - cy
            u = dx * np.cos(phi) + dy * np.sin(phi)
            v = -dx * np.sin(phi) + dy * np.cos(phi)
            theta_local = np.arctan2(v, u)
            
            c2 = rng.normal(0, config.edge_roughness_std / 2.0)
            c3 = rng.normal(0, config.edge_roughness_std / 3.0)
            c4 = rng.normal(0, config.edge_roughness_std / 4.0)
            r_rough = r * (1.0 + c2 * np.cos(2 * theta_local) + c3 * np.cos(3 * theta_local) + c4 * np.cos(4 * theta_local))
            
            a = r_rough * (1.0 + ecc)
            b = r_rough / (1.0 + ecc)
            dist_norm = np.sqrt((u / (a + 1e-8)) ** 2 + (v / (b + 1e-8)) ** 2)
            
            contact_mask = np.clip(1.0 - (dist_norm - 0.85) / 0.30, 0.0, 1.0)
            img = np.maximum(img, contact_mask)
            
        img = self.apply_edge_blooming(img, config.bloom_kappa)
        meta = {
            "class": "contact_holes",
            "pattern_type": config.pattern_type,
            "pitch": float(config.pitch),
            "radius": float(config.radius),
            "num_contacts": len(centers),
            "bloom_kappa": float(config.bloom_kappa),
            "seed": seed
        }
        return img.astype(np.float32), meta

    def generate_finfet(
        self,
        config: Optional[FinFETConfig] = None,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generates 256x256 FinFET / GAA Nano-Channels layout.
        """
        rng = np.random.RandomState(seed)
        if config is None:
            config = FinFETConfig(
                fin_pitch=rng.uniform(22.0, 44.0),
                fin_width=rng.uniform(8.0, 14.0),
                gate_pitch=rng.uniform(48.0, 88.0),
                gate_width=rng.uniform(14.0, 26.0),
                diff_sigma=rng.uniform(1.4, 2.6),
                resist_gamma=rng.uniform(14.0, 22.0),
                resist_thresh=rng.uniform(0.42, 0.50),
                bloom_kappa=rng.uniform(0.25, 0.45)
            )

        H, W = self.size, self.size
        topography = np.full((H, W), config.i_sub, dtype=np.float32)
        
        # 1. Vertical fins
        fin_mask = np.zeros((H, W), dtype=bool)
        fp = max(12, int(config.fin_pitch))
        fw = max(4, int(config.fin_width))
        for x in range(fp // 2, W, fp):
            x1 = max(0, x - fw // 2)
            x2 = min(W, x + fw // 2)
            fin_mask[:, x1:x2] = True
        topography[fin_mask] = config.i_fin
        
        # 2. Horizontal gates
        gate_mask = np.zeros((H, W), dtype=bool)
        gp = max(24, int(config.gate_pitch))
        gw = max(8, int(config.gate_width))
        for y in range(gp // 2, H, gp):
            y1 = max(0, y - gw // 2)
            y2 = min(H, y + gw // 2)
            gate_mask[y1:y2, :] = True
            
        topography[gate_mask & ~fin_mask] = config.i_gate
        topography[gate_mask & fin_mask] = config.i_channel
        
        # 3. Lithographic proximity blur & sigmoid dissolution
        blurred = ndimage.gaussian_filter(topography, sigma=config.diff_sigma)
        resist = 1.0 / (1.0 + np.exp(-config.resist_gamma * (blurred - config.resist_thresh)))
        
        # 4. SE Edge blooming
        img = self.apply_edge_blooming(resist, config.bloom_kappa)
        
        meta = {
            "class": "finfet",
            "fin_pitch": float(config.fin_pitch),
            "fin_width": float(config.fin_width),
            "gate_pitch": float(config.gate_pitch),
            "gate_width": float(config.gate_width),
            "diff_sigma": float(config.diff_sigma),
            "bloom_kappa": float(config.bloom_kappa),
            "seed": seed
        }
        return img.astype(np.float32), meta

    def generate_sram(
        self,
        config: Optional[SRAMConfig] = None,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generates 256x256 SRAM 6T Memory Bitcell layout.
        """
        rng = np.random.RandomState(seed)
        if config is None:
            config = SRAMConfig(
                cell_w=int(rng.choice([56, 64, 72])),
                cell_h=int(rng.choice([112, 128, 144])),
                active_width=int(rng.randint(12, 18)),
                gate_width=int(rng.randint(8, 14)),
                end_pullback_gap=int(rng.randint(10, 16)),
                diff_sigma=float(rng.uniform(1.6, 2.8)),
                resist_gamma=float(rng.uniform(15.0, 24.0)),
                resist_thresh=float(rng.uniform(0.38, 0.46)),
                bloom_kappa=float(rng.uniform(0.30, 0.50))
            )

        H, W = self.size, self.size
        cw, ch = config.cell_w, config.cell_h
        mask = np.zeros((H, W), dtype=np.float32)
        
        for cy in range(0, H, ch):
            for cx in range(0, W, cw):
                # Active diffusion rails (0.5 contrast)
                mask[cy+10:min(H, cy+ch-10), cx+8:min(W, cx+8+config.active_width)] = 0.5
                mask[cy+10:min(H, cy+ch-10), max(0, cx+cw-8-config.active_width):min(W, cx+cw-8)] = 0.5
                
                # Cross-coupled poly gates with jogs & pullbacks (0.85 contrast)
                # Gate 1
                y_end1 = cy + ch//2 - config.end_pullback_gap//2
                mask[cy+20:min(H, y_end1), cx+14:min(W, cx+14+config.gate_width)] = 0.85
                mask[min(H, y_end1-8):min(H, y_end1), cx+14:min(W, cx+cw//2+4)] = 0.85  # Jog
                
                # Gate 2 (Inverted)
                y_start2 = cy + ch//2 + config.end_pullback_gap//2
                mask[y_start2:min(H, cy+ch-20), max(0, cx+cw-14-config.gate_width):min(W, cx+cw-14)] = 0.85
                mask[y_start2:min(H, y_start2+8), max(0, cx+cw//2-4):min(W, cx+cw-14)] = 0.85  # Jog
                
                # Contact landing pads (0.95 contrast)
                mask[cy+14:cy+22, cx+10:cx+18] = 0.95
                mask[min(H, cy+ch-22):min(H, cy+ch-14), max(0, cx+cw-18):min(W, cx+cw-10)] = 0.95
                mask[cy+ch//2-4:cy+ch//2+4, cx+cw//2-4:cx+cw//2+4] = 0.95

        blurred = ndimage.gaussian_filter(mask, sigma=config.diff_sigma)
        resist = 1.0 / (1.0 + np.exp(-config.resist_gamma * (blurred - config.resist_thresh)))
        img = self.apply_edge_blooming(resist, config.bloom_kappa)
        
        meta = {
            "class": "sram",
            "cell_w": config.cell_w,
            "cell_h": config.cell_h,
            "diff_sigma": config.diff_sigma,
            "bloom_kappa": config.bloom_kappa,
            "seed": seed
        }
        return img.astype(np.float32), meta

    def sample_random(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Sample randomly across all 4 semiconductor morphology classes.
        """
        rng = np.random.RandomState(seed)
        choice = rng.choice(["line_space", "contact_holes", "finfet", "sram"])
        sub_seed = int(rng.randint(0, 1000000)) if seed is not None else None
        if choice == "line_space":
            return self.generate_line_space(seed=sub_seed)
        elif choice == "contact_holes":
            return self.generate_contact_array(seed=sub_seed)
        elif choice == "finfet":
            return self.generate_finfet(seed=sub_seed)
        else:
            return self.generate_sram(seed=sub_seed)

    def generate_ood_dataset(
        self,
        output_dir: Union[str, Path] = "data/synthetic",
        num_per_class: int = 100,
        base_seed: int = 42,
        degrade: bool = True
    ) -> Dict[str, Any]:
        """
        Generate complete 400-sample OOD benchmark suite into target directory.
        """
        from src.data.degradation import degrade_sem_numpy

        out_path = Path(output_dir)
        classes = ["line_space", "contact_holes", "finfet", "sram"]
        manifest = {"total_samples": num_per_class * len(classes), "classes": {}}
        
        for cls in classes:
            cls_dir = out_path / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            manifest["classes"][cls] = []
            
            for idx in range(num_per_class):
                seed = base_seed + idx * 17
                if cls == "line_space":
                    gt, meta = self.generate_line_space(seed=seed)
                elif cls == "contact_holes":
                    gt, meta = self.generate_contact_array(seed=seed)
                elif cls == "finfet":
                    gt, meta = self.generate_finfet(seed=seed)
                else:
                    gt, meta = self.generate_sram(seed=seed)
                    
                sample_id = f"{idx:04d}"
                np.save(cls_dir / f"gt_{sample_id}.npy", gt.astype(np.float32))
                
                if degrade:
                    noisy_lr, deg_meta = degrade_sem_numpy(gt, seed=seed)
                    np.save(cls_dir / f"noisy_lr_{sample_id}.npy", noisy_lr.astype(np.float32))
                    meta["degradation"] = deg_meta
                    
                with open(cls_dir / f"meta_{sample_id}.json", "w") as f:
                    json.dump(meta, f, indent=2)
                manifest["classes"][cls].append(sample_id)
                
        # Write root manifest
        with open(out_path / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
            
        print(f"[synthetic_generator] Generated {manifest['total_samples']} OOD samples into {output_dir}")
        return manifest


# Helper class for unit test compatibility
class SyntheticWaferEngine:
    """Parametric wafer morphology generator for unit verification."""
    @staticmethod
    def generate_line_space(h=256, w=256, pitch=32, duty_cycle=0.5, angle=0.0):
        x = np.arange(w)
        y = np.arange(h)
        xx, yy = np.meshgrid(x, y)
        proj = xx * np.cos(angle) + yy * np.sin(angle)
        phase = (proj % pitch) / pitch
        pattern = np.where(phase < duty_cycle, 1.0, 0.0).astype(np.float32)
        return pattern

    @staticmethod
    def generate_contact_holes(h=256, w=256, pitch=48, radius=12):
        img = np.zeros((h, w), dtype=np.float32)
        for y0 in range(pitch // 2, h, pitch):
            for x0 in range(pitch // 2, w, pitch):
                y, x = np.ogrid[:h, :w]
                mask = ((x - x0) ** 2 + (y - y0) ** 2) <= (radius ** 2)
                img[mask] = 1.0
        return img

    @staticmethod
    def generate_finfet(h=256, w=256, fin_pitch=24, gate_pitch=64):
        img = np.zeros((h, w), dtype=np.float32)
        for x0 in range(12, w, fin_pitch):
            img[:, max(0, x0 - 4):min(w, x0 + 4)] = 0.6
        for y0 in range(20, h, gate_pitch):
            img[max(0, y0 - 8):min(h, y0 + 8), :] += 0.4
        return np.clip(img, 0.0, 1.0)

    @staticmethod
    def generate_sram_bitcell(h=256, w=256):
        img = np.zeros((h, w), dtype=np.float32)
        for y in range(16, h, 64):
            for x in range(16, w, 64):
                img[y:y+24, x:x+16] = 0.8
                img[y+20:y+44, x+32:x+48] = 0.8
                img[y+8:y+16, x:x+48] = 0.5
        return img

    @staticmethod
    def apply_ler(line_img, sigma_ler=1.5, xi=10.0):
        n = line_img.shape[0]
        return SemiconductorSyntheticGenerator.synthesize_palasantzas_ler(length=n, sigma_ler=sigma_ler, xi=xi, alpha=0.7)
