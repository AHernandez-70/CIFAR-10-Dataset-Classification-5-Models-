# feedforward neural network 

import torch.nn as nn

class FFNN(nn.Module):
    def __init__(self, in_features=3 * 32 * 32, hidden=(512, 256), num_classes=10, dropout=0.3):
        super().__init__()
        layers = [nn.Flatten()]
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)