# This file implements the multiple instance model architectures for training on patches of high resolution data.
import torch
from torch import nn
import torchvision.models as tvModels
from model_architectures import AttentionPooler

class MILModel(nn.Module):
    """
    Patch-based multiple instance learning module for upsampled color fundus photographs.
    The model uses a pretrained/ubiquitous feature backbone, such as resNet or effNet.
    The incoming image is split into patches of 224 ** 2, the patches are then run through the feature backbone to extract one embedding for each patch.
    The embeddings are pooled using the user's method of choice into the latent space for one image, before the latent space is classified with an MLP.
    """

    def __init__(self, embedDims: int, pool: str, classifierHiddenDims: list[int], numClasses:int, featureExtractor: nn.Module):
        """
        embedDims: latent space dimension
        pool: type of pooling applied across embeddings of patches to produce one embedding for one image.
        classifierHiddenDims: hidden dimensions for latent space MLP classifier
        numClasses: number of output classes
        feature extractor: patch to latent space conversion backbone
        """
        super().__init__()

        # 1. Patch generation
        self.patchify = torch.nn.Unfold(kernel_size=224, stride=224)

        # 2. Feature extraction
        self.featureExtractor = featureExtractor
        # First, identify the head of the feature extractor, and modify it to output embedDims features.
        if isinstance(self.featureExtractor, tvModels.ResNet):
            # 'fc' is classifier submodule
            self.featureExtractor.fc = nn.Linear(self.featureExtractor.fc.in_features, embedDims)
        elif isinstance(self.featureExtractor, tvModels.EfficientNet):
            # 'classifier' is the submodule
            self.featureExtractor.classifier[1] = nn.Linear(self.featureExtractor.classifier[1].in_features, embedDims)
        else:
            raise ValueError(f"Expected resnet or effnet as feature backbone, got {type(featureExtractor)} instead.")

        # 3. Latent space transformation
        if pool == "globalAverage":
            self.pooler = nn.Sequential(torch.nn.AdaptiveAvgPool1d(1), nn.Flatten(1))
        elif pool == "globalMax":
            self.pooler = nn.Sequential(torch.nn.AdaptiveMaxPool1d(1), nn.Flatten(1))
        elif pool == "attention":
            self.pooler = AttentionPooler(embedDims)
        else:
            raise ValueError(f"Unknown pooler type: {pool}. Chose from globalMax, globalAverage, and attention.")

        # 4. Classifier
        classifierNet = [
            nn.Linear(embedDims, classifierHiddenDims[0]),
            nn.ReLU()
        ]
        for i in range(len(classifierHiddenDims) - 1):
            classifierNet.extend(
                [
                    nn.Linear(classifierHiddenDims[i], classifierHiddenDims[i + 1]),
                    nn.ReLU()
                ])
        classifierNet.append(nn.Linear(classifierHiddenDims[-1], numClasses))

        self.classifier = nn.Sequential(*classifierNet)

    def forward(self, upsampledImage: torch.Tensor) -> torch.Tensor:
        # Input has shape (B, C, H, W)
        B, C, H, W = upsampledImage.shape
        # Apply patchify to produce (B, C * 224 * 224, n_patches) (if H, W = 2464, 2464, then n_patches = 11 ** 2 = 121)
        patches = self.patchify(upsampledImage)


        patches = patches.permute(0, 2, 1)  # (B, n_patches, C * 224 * 224)
        n_patches = patches.shape[1]

        # patches = patches.view(B, n_patches, C, 224, 224)
        #
        # patchEmbeddings = []
        # for thisPatch in torch.unbind(patches, dim=1):
        #     # thisPatch.shape = (B, C, 224, 224)
        #     thisPatchEmbedding = self.featureExtractor(thisPatch).unsqueeze(-1) # (B, embedDims, 1)
        #     patchEmbeddings.append(thisPatchEmbedding)
        #
        # patchEmbeddings = torch.cat(patchEmbeddings, dim=2)       # (B, embedDims, n_patches)
        # finalEmbeddings = self.pooler(patchEmbeddings)             # (B, embedDims)
        # logits = self.classifier(finalEmbeddings)                  # (B, numClasses)

        patches = patches.reshape(B * n_patches, C, 224, 224)
        embeds = self.featureExtractor(patches)   # (B * nPatches, embedDims)
        embeds = embeds.reshape(B, n_patches, embeds.shape[-1]).permute(0, 2, 1)  # (B, embedDims, n_patches)
        final = self.pooler(embeds)
        logits = self.classifier(final)


        return logits