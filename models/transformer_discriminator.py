from models.cnn_discriminator import *


class Transformer(Conditional):
    def __init__(self, c):
        super().__init__(c)
        d = c["dim"]
        p = c["patch"]
        self.conv = sn(nn.Conv1d(21 + c["embedding"], d, p, p))
        self.pos = nn.Parameter(0.02 * torch.randn(1, 400 // p, d))
        self.net = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, c["heads"], c["ff"], dropout=0.0, batch_first=True
            ),
            c["layers"],
        )
        self.score = sn(nn.Linear(d, 1))

    def encode(self, x):
        return self.net(self.conv(x).transpose(1, 2) + self.pos).mean(1)
