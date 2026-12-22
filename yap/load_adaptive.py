"""PyTorch inference for the complete adaptive Yap model."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from load_native import load_model


def features(p):
    """Summarize blank mass, class competition and adjacent-step agreement."""
    blank = p[:, :, 0]
    letters = p[:, :, 1:]
    top = letters.amax(2)
    other = (1 - blank - top).clamp_min(0)
    uncertainty = 1 - torch.maximum(blank, top)
    same = (letters[1:] * letters[:-1]).sum(2)
    edge = same[:1] * 0
    z = torch.stack([
        blank, top, other, uncertainty,
        torch.log(other + 1e-6) / 12,
        torch.log(uncertainty.clamp_min(0) + 1e-6) / 12,
        torch.cat([edge, same], 0), torch.cat([same, edge], 0),
        (letters * letters).sum(2),
    ], 2)
    # First 30 steps cover the text region before right padding.
    return z.permute(1, 2, 0)[:, :, :30]


class Verify(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(9, 32, 3, padding=1), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv1d(32, 24, 3, padding=1), nn.SiLU(),
        )
        self.score = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, z):
        y = self.net(z)
        return self.score(torch.cat([y.amax(2), y.mean(2)], 1)).flatten()


class AdaptiveYap(nn.Module):
    def __init__(self, directory):
        super().__init__()
        blank = torch.zeros(1, 1, 2201)
        blank[..., 0] = 1
        self.register_buffer('blank', blank, persistent=False)
        self.clear = load_model(directory)
        self.low = load_model(directory)
        self.verifier = Verify()
        self.screen = nn.Sequential(
            nn.Conv2d(1,12,5,2,2), nn.ReLU(), nn.Conv2d(12,24,3,2,1),
            nn.ReLU(), nn.Conv2d(24,24,3,2,1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(24,1))
        self.presence = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.Identity(), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,24,3,padding=1), nn.Identity(), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24,32,3,padding=1), nn.Identity(), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32,1))
        state = torch.load(directory / 'fade_components.pt', map_location='cpu', weights_only=True)
        for name in ('low', 'verifier', 'screen', 'presence'):
            getattr(self, name).load_state_dict(state[name])

    def probabilities(self, x):
        grad = (x[:,:,1:,:216] - x[:,:,:-1,:216]).abs()
        peak = F.avg_pool2d(grad,12,2).amax((1,2,3)) * 255
        w = ((peak-17)/4).clamp(0,1).view(1,-1,1)
        up = torch.cat((x[:,:,1:,:],x[:,:,-1:,:]),2)
        down = torch.cat((x[:,:,:1,:],x[:,:,:-1,:]),2)
        a,b,c = self.low(torch.cat((x,up,down))).chunk(3,1)
        p = torch.softmax((2*a+b+c)*.25*(1-w) + self.clear(x)*w,2)
        return p

    def forward(self, x):
        p = self.probabilities(x)
        score = self.verifier(features(p))
        screen = self.screen(x[:,:,:,:192]).flatten()
        presence = self.presence(x[:,:,:,:96]).flatten()
        bright = (screen > 0) | ((presence > 12) & (screen > -.75))
        maxima = p.amax(2)
        risk = (1-maxima).sum(0)
        keep = (score > torch.where(bright,2.15,3.35)) & (presence > -1)
        keep = keep & (risk < 2.5) & ((risk < 1.5) | (maxima.amin(0) > .35))
        keep = keep & (x[:,:,:,:64].amin((1,2,3)) < .83)
        return torch.where(keep.view(1, -1, 1), p, self.blank)


def load_adaptive(directory=None):
    root = Path(directory) if directory else Path(__file__).resolve().parent
    return AdaptiveYap(root).eval()
