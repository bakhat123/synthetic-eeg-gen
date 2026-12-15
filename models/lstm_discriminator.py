from models.cnn_discriminator import *


class LSTM(Conditional):
    def __init__(self, c):
        super().__init__(c)
        h = c["hidden"]
        p = c["patch"]
        self.conv = sn(nn.Conv1d(21 + c["embedding"], h, p, p))
        self.rnn = nn.LSTM(h, h, batch_first=True)
        self.score = sn(nn.Linear(h, 1))

    def encode(self, x):
        return self.rnn(self.conv(x).transpose(1, 2))[0].mean(1)
