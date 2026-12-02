"""FlatNet: our convolutional network. One photo in, one of four classes out.

    photo      3 x 224 x 224
    stem       two 3x3 convolutions with stride 2      64 x 56 x 56
    stage 1    2 residual blocks                       64 x 56 x 56
    stage 2    2 residual blocks, stride 2            128 x 28 x 28
    stage 3    2 residual blocks, stride 2            256 x 14 x 14
    stage 4    2 residual blocks, stride 2            384 x  7 x  7
    average over the 7x7 places, dropout, one linear layer -> 4 classes

Random initial weights, nothing pretrained. The network sees only the photo.
"""
import torch.nn as nn
import torch.nn.functional as F

NAMES = {0: "Not an apartment", 1: "Unfinished", 2: "Old", 3: "Fresh renovation"}
N_CLASSES = len(NAMES)
WIDTHS = (64, 128, 256, 384)


def conv_bn(c_in, c_out, kernel, stride):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(c_out))


class Block(nn.Module):
    """Residual block: two convolutions, and the input is added to the output so that gradients pass easily."""

    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = conv_bn(c_in, c_out, 3, stride)
        self.conv2 = conv_bn(c_out, c_out, 3, 1)
        same = c_in == c_out and stride == 1
        self.skip = nn.Identity() if same else conv_bn(c_in, c_out, 1, stride)

    def forward(self, x):
        y = self.conv2(F.relu(self.conv1(x)))
        return F.relu(y + self.skip(x))


class FlatNet(nn.Module):
    def __init__(self, n_outputs=N_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(3, 32, 3, 2), nn.ReLU(), conv_bn(32, WIDTHS[0], 3, 2), nn.ReLU())
        blocks, c_in = [], WIDTHS[0]
        for stage, c_out in enumerate(WIDTHS):
            blocks += [Block(c_in, c_out, 1 if stage == 0 else 2), Block(c_out, c_out, 1)]
            c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(0.2)
        self.classify = nn.Linear(c_in, n_outputs)

    def features(self, x):
        """384 x 7 x 7 map: what the network found in every place of the photo."""
        return self.blocks(self.stem(x))

    def head(self, fmap):
        return self.classify(self.dropout(fmap.mean((2, 3))))

    def forward(self, x):
        return self.head(self.features(x))


def normalize(x):
    """Pixels 0..255 -> numbers around 0."""
    return (x.float() / 255 - 0.5) / 0.25
