import torch
from torch import nn
from torch.nn import functional as F


class PatternProposalRefinement(nn.Module):
    def __init__(self, hidden_dim, pattern_count, intermediate_dim, num_levels):
        super().__init__()
        self.num_levels = num_levels
        self.patterns = nn.Parameter(torch.empty(pattern_count, hidden_dim))
        self.normalization = nn.LayerNorm(hidden_dim)
        self.weight_generator = nn.Sequential(
            nn.Linear(hidden_dim + 4 + num_levels, intermediate_dim),
            nn.SiLU(),
            nn.Linear(intermediate_dim, pattern_count),
        )
        self.output_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.normal_(self.patterns, std=.02)
        nn.init.zeros_(self.output_proj.weight)

    def forward(self, features, boxes, source_levels):
        geometry = torch.cat((boxes[..., :2], boxes[..., 2:].clamp_min(1e-4).log()), dim=-1)
        levels = F.one_hot(source_levels, self.num_levels).to(features.dtype)
        inputs = torch.cat((self.normalization(features), geometry.to(features.dtype), levels), dim=-1)
        weights = self.weight_generator(inputs).float().softmax(dim=-1)
        mixed = weights.to(self.patterns.dtype) @ self.patterns
        return features + self.output_proj(mixed).to(features.dtype)
