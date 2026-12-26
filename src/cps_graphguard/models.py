"""Static-graph autoencoders operating on batches of independent snapshots."""

import torch
from torch import nn
from torch_geometric.nn import GCNConv

from .gsp import laplacian


class GCNAutoencoder(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.encoder = GCNConv(channels, 12)
        self.decoder = GCNConv(12, 1)

    def forward(self, features, edge_index):
        hidden = self.encoder(features, edge_index).relu()
        return self.decoder(hidden, edge_index).squeeze(-1)


def reconstruction_scores(train, unseen, graph, seed, epochs=60, use_gsp=False):
    """Learn normal signals by MSE and score the largest squared node error."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    lap = torch.tensor(laplacian(graph), dtype=torch.float32)
    edge_index = (lap < 0).nonzero().T.contiguous()
    high_pass = lap / lap.diag().clamp_min(1)[:, None]

    def features(x):
        if use_gsp:
            # The second channel measures deviation from the neighbor mean.
            return torch.stack((x, x @ high_pass.T), dim=-1)
        return x.unsqueeze(-1)

    target = torch.tensor(train, dtype=torch.float32)
    inputs = features(target)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GCNAutoencoder(inputs.size(-1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = (model(inputs, edge_index) - target).square().mean()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        x = torch.tensor(unseen, dtype=torch.float32)
        error = model(features(x), edge_index) - x
        return error.square().amax(dim=1).numpy()
