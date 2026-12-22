"""Vanilla RNN: the 41 features of a record are read as a sequence."""
import torch
from torch import nn

class RNNNet(nn.Module):
    def __init__(self, classes, hidden=64):
        super().__init__()
        self.rnn = nn.RNN(1, hidden, batch_first=True)
        self.out = nn.Linear(hidden, classes)

    def features(self, x):
        states, _ = self.rnn(x.unsqueeze(-1))
        return states.mean(dim=1)

    def forward(self, x):
        return self.out(self.features(x))
