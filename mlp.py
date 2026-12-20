# MLP intrusion detector.
from torch import nn


class MLP(nn.Module):
    # input -> [Linear -> ReLU -> Dropout] for every hidden layer -> Linear -> 1 logit
    def __init__(self, n_features, hidden=(256, 128), dropout=0.2):
        super().__init__()
        layers = []
        size_in = n_features
        for size_out in hidden:
            layers += [nn.Linear(size_in, size_out), nn.ReLU(), nn.Dropout(dropout)]
            size_in = size_out
        layers.append(nn.Linear(size_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # one logit per flow; sigmoid(logit) = probability of an attack
        return self.net(x).squeeze(1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
