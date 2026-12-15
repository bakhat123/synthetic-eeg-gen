from models.generator import *
from torch.nn.utils.parametrizations import spectral_norm as sn


class Conditional(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.emb = nn.Embedding(2, c["embedding"])

    def forward(self, x, y):
        x = torch.cat([x, self.emb(y).unsqueeze(-1).expand(-1, -1, x.size(-1))], 1)
        return self.score(self.encode(x)).flatten()


class CNN(Conditional):
    def __init__(self, c):
        super().__init__(c)
        w = c["width"]
        a = 21 + c["embedding"]
        layers = []
        for b in [w, w, 2 * w, 2 * w]:
            layers.extend([sn(nn.Conv1d(a, b, 9, 2, 4)), nn.LeakyReLU(0.2)])
            a = b
        self.net = nn.Sequential(*layers)
        self.score = sn(nn.Linear(a, 1))

    def encode(self, x):
        return self.net(x).mean(-1)
