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

        # group 1: convolutional blocks for hierarchical feature pooling and simultaneous compression
        group1_numBlocks = int(math.log2(n) - math.log2(embeddingDims)) # number of times you can reduce features by a factor of two while remaining above embeddingDims
        for i in range(group1_numBlocks):
            in_features = n
            out_features = (n:= n//2)
            net.extend([
                nn.Conv2d(in_features, out_features, kernel_size=(3, 3), padding="same", groups=(hiddenLayers if groupHiddenLayers and i == 0 else 1)),
                nn.BatchNorm2d(out_features),
                nn.ReLU()
            ]) #  (B, 3850, 24, 16) --> (B, 1925, 12, 8) --> (B, 962, 6, 4) --> (B, 481, 3, 2)

        # group 2: pointwise convolution to bring features down to embed dim
        net.extend(
            [
                nn.Conv2d(n, embeddingDims, kernel_size=(1, 1), padding='valid', stride=1),
                nn.BatchNorm2d(embeddingDims),
                nn.ReLU()
            ]
        ) # (B, 256, 3, 2)

        # group 3: compress spatial dimensions
        net.append(nn.AdaptiveAvgPool2d((1, 1))) # (B, 256, 1, 1)

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x).squeeze(-1).squeeze(-1)