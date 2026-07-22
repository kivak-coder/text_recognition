import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    def __init__(self, img_channels, num_classes, hidden_size=256):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(img_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        )

        self.rnn_input_size = 256 * 4

        self.rnn = nn.LSTM(
            input_size=self.rnn_input_size,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.5
        )

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        conv_out = self.cnn(x)
        batch, channels, height, width = conv_out.size()
        conv_out = conv_out.permute(0, 3, 1, 2)
        rnn_input = conv_out.contiguous().view(batch, width, channels * height)
        rnn_out, _ = self.rnn(rnn_input)
        logits = self.fc(rnn_out)
        logits = logits.permute(1, 0, 2)
        log_probs = F.log_softmax(logits, dim=2)
        return log_probs
