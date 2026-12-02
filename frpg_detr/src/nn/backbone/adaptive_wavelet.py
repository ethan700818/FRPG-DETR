import torch
from torch import nn
from torch.nn import functional as F


def haar_split(x):
    height, width = x.shape[-2:]
    padded = F.pad(x, (0, width % 2, 0, height % 2), mode='replicate')
    phases = F.pixel_unshuffle(padded, 2).unflatten(1, (x.shape[1], 4))
    tl, tr, bl, br = phases.unbind(2)
    bands = torch.stack((tl + tr + bl + br, tl - tr + bl - br,
                         tl + tr - bl - br, tl - tr - bl + br), dim=2) * .5
    return bands, (height, width)


def haar_merge(bands, output_size):
    ll, lh, hl, hh = bands.unbind(2)
    phases = torch.stack((ll + lh + hl + hh, ll - lh + hl - hh,
                          ll + lh - hl - hh, ll - lh - hl + hh), dim=2) * .5
    reconstructed = F.pixel_shuffle(phases.flatten(1, 2), 2)
    height, width = output_size
    return reconstructed[:, :, :height, :width]


class AdaptiveWaveletResidual(nn.Module):

    def __init__(self, in_channels, channels):
        super().__init__()
        if channels < 1:
            raise ValueError('Wavelet residual channels must be positive')
        self.input_proj = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.subband_conv = nn.Conv2d(4 * channels, 4 * channels, 3, padding=1,
                                     groups=4 * channels, bias=False)
        self.band_gate = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.SiLU(),
            nn.Conv2d(channels, 4 * channels, 1),
        )
        self.band_scale = nn.Parameter(torch.full((1, channels, 4, 1, 1), .1))
        self.spatial_conv = nn.Conv2d(channels, channels, 3, padding=1,
                                     groups=channels, bias=False)
        self.output_proj = nn.Conv2d(channels, in_channels, 1, bias=False)
        nn.init.zeros_(self.output_proj.weight)

    def forward(self, x):
        narrowed = self.input_proj(x)
        bands, output_size = haar_split(narrowed)
        context = bands[:, :, 0] * .5
        weights = 2 * self.band_gate(context).sigmoid().unflatten(1, (narrowed.shape[1], 4))
        filtered = self.subband_conv(bands.flatten(1, 2)).unflatten(1, (narrowed.shape[1], 4))
        wavelet_features = haar_merge(filtered * weights * self.band_scale, output_size)
        residual = self.spatial_conv(narrowed) + wavelet_features
        return x + self.output_proj(residual)
