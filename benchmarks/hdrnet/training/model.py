"""The HDRNetCurves predictor for the released Local Laplacian normal_1024 checkpoint."""
import torch
from torch import nn
from torch.nn import functional as F


class HDRNet(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        weights = {k: torch.from_numpy(checkpoint[k].copy()) for k in checkpoint.files if "/" in k}

        def conv(name, stride=1):
            kernel = weights.pop(f"coefficients/{name}/weights").permute(3, 2, 0, 1).contiguous()
            bias = weights.pop(f"coefficients/{name}/biases", None)
            out_channels, channels, width, _ = kernel.shape
            layer = nn.Conv2d(channels, out_channels, width, stride=stride,
                              padding=width // 2 if stride == 1 else 0, bias=bias is not None)
            layer.weight = nn.Parameter(kernel)
            if bias is not None:
                layer.bias = nn.Parameter(bias)
            return layer

        def linear(name):
            weight = weights.pop(f"coefficients/global/{name}/weights").T.contiguous()
            bias = weights.pop(f"coefficients/global/{name}/biases")
            layer = nn.Linear(weight.shape[1], weight.shape[0])
            layer.weight, layer.bias = nn.Parameter(weight), nn.Parameter(bias)
            return layer

        self.splat = nn.ModuleList(conv(f"splat/conv{i}", 2) for i in range(1, 5))
        self.global_conv = nn.ModuleList(conv(f"global/conv{i}", 2) for i in range(1, 3))
        self.fc1, self.fc2, self.fc3 = (linear(f"fc{i}") for i in range(1, 4))
        self.local1, self.local2 = conv("local/conv1"), conv("local/conv2")
        self.predict = conv("prediction/conv1")
        self.ccm = nn.Parameter(weights.pop("guide/ccm"))
        self.ccm_bias = nn.Parameter(weights.pop("guide/ccm_bias"))
        self.shifts = nn.Parameter(weights.pop("guide/shifts").reshape(3, 16))
        self.slopes = nn.Parameter(weights.pop("guide/slopes").reshape(3, 16))
        self.mixing = nn.Parameter(weights.pop("guide/channel_mixing/weights").reshape(3))
        self.offset = nn.Parameter(weights.pop("guide/channel_mixing/biases"))
        if weights:
            raise ValueError(f"Unused checkpoint tensors: {list(weights)}")

    def coefficient_grid(self, low):
        x = low.permute(0, 3, 1, 2)
        # TensorFlow SAME on an even-sized input and stride 2 pads only right and bottom.
        for conv in self.splat:
            x = conv(F.pad(x, (0, 1, 0, 1))).relu()
        global_features = x
        for conv in self.global_conv:
            global_features = conv(F.pad(global_features, (0, 1, 0, 1))).relu()
        global_features = global_features.permute(0, 2, 3, 1).flatten(1)
        global_features = self.fc3(self.fc2(self.fc1(global_features).relu()).relu())
        features = self.local2(self.local1(x).relu()) + global_features[:, :, None, None]
        coeff = self.predict(features.relu())
        return coeff.reshape(-1, 4, 3, 8, 16, 16).permute(0, 4, 5, 3, 2, 1).contiguous()

    def guide(self, image):
        color = image @ self.ccm + self.ccm_bias
        curve = ((color[..., None] - self.shifts).relu() * self.slopes).sum(-1)
        return ((curve * self.mixing).sum(-1) + self.offset).clamp(0., 1.)

    def forward(self, low, image):
        return self.coefficient_grid(low), self.guide(image)
