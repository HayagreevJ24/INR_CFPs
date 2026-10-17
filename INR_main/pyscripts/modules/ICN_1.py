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

        # group 1: directly intermix spatial information

        # Shrink spatial locations to 1 x 1
        # TODO: Probabilistic implementation using attention mechanism
        net.append(nn.AdaptiveAvgPool2d((1, 1))) # (B, 256, 1, 1)

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x).squeeze(-1).squeeze(-1)

    