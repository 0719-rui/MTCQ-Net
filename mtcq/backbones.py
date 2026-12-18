import torch
from torch import nn
from ultralytics.nn.modules import Conv


class FrozenNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(channels))
        self.register_buffer("bias", torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, x):
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        offset = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1) + offset.view(1, -1, 1, 1)


def _conv(cin, cout, k=3, stride=1, activate=True):
    layer = Conv(cin, cout, k, stride, act=nn.ReLU() if activate else False)
    layer.bn = FrozenNorm(cout)
    nn.init.kaiming_normal_(layer.conv.weight, mode="fan_out", nonlinearity="relu")
    return layer


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, *, project=False, split_relu=False):
        super().__init__()
        down = cin != cout
        self.main = nn.Sequential(_conv(cin, cout, stride=2 if down else 1), _conv(cout, cout, activate=False))
        if down:
            self.shortcut = nn.Sequential(nn.AvgPool2d(2, 2, ceil_mode=True), _conv(cin, cout, 1, activate=False))
        elif project:
            self.shortcut = _conv(cin, cout, 1, activate=False)
        else:
            self.shortcut = nn.Identity()
        self.activation = nn.Identity() if split_relu else nn.ReLU()

    def forward(self, x):
        return self.activation(self.main(x) + self.shortcut(x))


def route(module, index, source):
    module.i, module.f = index, source
    module.type = type(module).__name__
    module.np = sum(p.numel() for p in module.parameters())
    return module


def install_r18(layers):
    # Keep P3, P4 and P5 at indices 3, 7 and 9 for both backbones.
    stages = [
        nn.Sequential(_conv(3, 32, stride=2), _conv(32, 32), _conv(32, 64), nn.MaxPool2d(3, 2, 1)),
        nn.Sequential(ResidualBlock(64, 64, project=True), ResidualBlock(64, 64)),
        ResidualBlock(64, 128),
        ResidualBlock(128, 128),
        ResidualBlock(128, 256, split_relu=True),
        nn.ReLU(),
        ResidualBlock(256, 256, split_relu=True),
        nn.ReLU(),
        ResidualBlock(256, 512),
        ResidualBlock(512, 512),
    ]
    replacements = dict(enumerate(stages))
    for i, width in ((19, 128), (14, 256), (10, 512)):
        replacements[i] = Conv(width, 256, 1, act=False)
    for i, layer in replacements.items():
        layers[i] = route(layer, i, layers[i].f)
    return set(replacements)


def apply_ranks(net, ranks, replaced):
    """Build low-rank factors for the selected layers."""
    for path, rank in ranks.items():
        if int(path.split(".")[1]) in replaced:
            continue
        block = net.get_submodule(path)
        if isinstance(block, nn.Linear):
            pair = nn.Sequential(
                nn.Linear(block.in_features, rank, bias=False),
                nn.Linear(rank, block.out_features, bias=block.bias is not None),
            )
        elif type(block) is Conv and block.conv.groups == 1:
            conv = block.conv
            reduce = nn.Conv2d(conv.in_channels, rank, conv.kernel_size, conv.stride, conv.padding, bias=False)
            block.conv = nn.Conv2d(rank, conv.out_channels, 1, bias=conv.bias is not None)
            pair = nn.Sequential(reduce, block)
        else:
            raise ValueError(f"Unsupported factorization target {path}")
        if hasattr(block, "i"):
            route(pair, block.i, block.f)
        parent, key = path.rsplit(".", 1)
        setattr(net.get_submodule(parent), key, pair)
