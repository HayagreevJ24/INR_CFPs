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

        # group 1: 1x1 pointwise convolutions to shrink feature dimension directly to embedDims. Use 255 instead of 256 for grouped convolutions by layer
        net.extend(
            [
                nn.Conv2d(n, 255, kernel_size=(1, 1), groups=hiddenLayers if groupHiddenLayers else 1), 
                nn.BatchNorm2d(255), 
                nn.ReLU()
            ]
        )

        # Intermediate convolution to bring the features to a power of 2
        net.extend(
            [
                nn.Conv2d(255, 256, kernel_size=(1, 1)), 
                nn.BatchNorm2d(256), 
                nn.ReLU()
            ]
        )
        # group 2: Dense convs + hierarchical feature pooling

        group2_numBlocks = 3
        channels = 256
        for i in range(group2_numBlocks):
            block = [
                nn.Conv2d(channels, (channels := channels * 2) , kernel_size=(3, 3), padding="same", stride=1), # dense convolution, does not shrink spatial dimensions
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=(3, 3), stride=2, padding=1) # downsample
            ]
            net.extend(block)
        # (B, 256, 24, 16) --> (B, 512, 12, 8) --> (B, 1024, 6, 4) --> (B, 2048, 3, 2)

        # Shrink spatial locations to 1 x 1
        # TODO: Probabilistic implementation using attention mechanism
        net.append(nn.AdaptiveAvgPool2d((1, 1))) # (B, 2048, 1, 1)
        net.append(nn.Flatten(start_dim=1))  # (B, 2048)
        self.net = nn.Sequential(*net)
        
    def forward(self, x):
        return self.net(x)