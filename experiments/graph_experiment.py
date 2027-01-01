import torch
import torch.nn as nn
from torch.fx import symbolic_trace


class SkipCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.relu = nn.ReLU()
        self.out = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x):
        a = self.relu(self.conv1(x))
        b = self.relu(self.conv2(a))
        return self.out(torch.cat([a, b], dim=1))


def main():
    model = SkipCNN().eval()
    traced = symbolic_trace(model)

    print(traced.graph)


if __name__ == "__main__":
    main()