import torch
import torch.nn as nn
import torch.nn.functional as F

class TestTimeAugmentation(nn.Module):
    """
    8-fold geometric Test-Time Augmentation (TTA).
    Evaluates 4 rotations x 2 flips and inverts the transformations before averaging.
    Provides significant PSNR/SSIM boost on competition test sets.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # 1. Identity
        out = self.model(x)
        
        # 2. Rot 90
        x_rot90 = torch.rot90(x, 1, [-2, -1])
        out += torch.rot90(self.model(x_rot90), -1, [-2, -1])
        
        # 3. Rot 180
        x_rot180 = torch.rot90(x, 2, [-2, -1])
        out += torch.rot90(self.model(x_rot180), -2, [-2, -1])
        
        # 4. Rot 270
        x_rot270 = torch.rot90(x, 3, [-2, -1])
        out += torch.rot90(self.model(x_rot270), -3, [-2, -1])
        
        # 5. Flip LR
        x_flip = torch.flip(x, [-1])
        out += torch.flip(self.model(x_flip), [-1])
        
        # 6. Flip LR + Rot 90
        x_f90 = torch.rot90(x_flip, 1, [-2, -1])
        out += torch.flip(torch.rot90(self.model(x_f90), -1, [-2, -1]), [-1])
        
        # 7. Flip LR + Rot 180
        x_f180 = torch.rot90(x_flip, 2, [-2, -1])
        out += torch.flip(torch.rot90(self.model(x_f180), -2, [-2, -1]), [-1])
        
        # 8. Flip LR + Rot 270
        x_f270 = torch.rot90(x_flip, 3, [-2, -1])
        out += torch.flip(torch.rot90(self.model(x_f270), -3, [-2, -1]), [-1])
        
        return out / 8.0


class ModelEnsemble(nn.Module):
    """
    Weighted Model Ensemble combining multiple distinct architectures (e.g. S-NAFNet + Restormer + FFT-Net).
    """
    def __init__(self, models, weights=None, use_tta=False):
        super().__init__()
        self.models = nn.ModuleList([TestTimeAugmentation(m) if use_tta else m for m in models])
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        self.weights = weights

    def forward(self, x):
        outputs = [w * model(x) for w, model in zip(self.weights, self.models)]
        return torch.clamp(sum(outputs), 0.0, 1.0)
