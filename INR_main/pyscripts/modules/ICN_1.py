"""
ICN - INR Convolutional Network

Architecture implementation for INR feature extractor when neurons have been spatially oriented in a regular grid.

Input to the model: INR weights
Output: latent feature map, which can be passed to a dense MLP for disease classification.
__init__ args: embeddingDims: size of the latent dimension
"""
import math
import torch.nn as nn

class ICN(nn.Module):
    """
    Input size: (B, n, d_H, d_W)
    Output size: (B, l)
    - l: embedding dims given by user
    - d_H, d_W: spatial dimensions of the meshgrid representation of neurons. d_H * d_W = d.
    ALL SHAPES BELOW are traced using the example of d = 384, d_H = 16, d_W = 24, and n = 3850
    """

    def __init__(self, hiddenFeatures: int, hiddenLayers:int,  embeddingDims: int, groupHiddenLayers:bool=False, activation_fn:str="wire"):
        super().__init__()
        net = []
        n = (hiddenFeatures + 1) * hiddenLayers * (2 if activation_fn == "wire" else 1)

        # group 1: 1x1 pointwise convolutions to shrink feature dimension to the smallest factor greater than embedDims
        # 3850 --> 1925 --> 962 --> 481
        group1_numLayers = int(math.log2(n) - math.log2(embeddingDims)) # number of times you can reduce features by a factor of two while remaining above embeddingDims
        for i in range(group1_numLayers):
            net.extend([
                nn.Conv2d(n, (n := n // 2), kernel_size=(1, 1), groups=(hiddenLayers if groupHiddenLayers and i == 0 else 1)),  # (B, 3850, 24, 16) --> (B, 1925, 24, 16) --> (B, 962, 24, 16) --> (B, 481, 24, 16)
                nn.BatchNorm2d(n),
                nn.ReLU()
            ])
        # now n holds # output_channels from group 1

        group2_numBlocks = 5
        for i in range(group2_numBlocks):
            if i == 0:
                in_channels = n
                out_channels = embeddingDims
            else:
                in_channels = out_channels = 256
            block = [
                nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), padding="same", stride=1), # dense convolution, does not shrink spatial dimensions
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=(3, 3), stride=2, padding=1) # downsample
            ]
            net.extend(block)
        # (B, 481, 24, 16) --> (B, 256, 12, 8) --> (B, 256, 6, 4) --> (B, 256, 3, 2) --> (B, 256, 2, 1) --> (B, 256, 1, 1)

        # Shrink spatial locations to 1 x 1
        # TODO: Probabilistic implementation using attention mechanism
        # net.append(nn.AdaptiveAvgPool2d((1, 1))) # (B, 256, 1, 1) # not needed anymore, spatial locations are being shrunk to a point by conv blocks

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x).squeeze(-1).squeeze(-1)

    