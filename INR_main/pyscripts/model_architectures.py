 # Stage 3 and Stage 4: Cataract vs Healthy Binary Classifier

"""
This file implements the classes FCClassifier, CNNClassifier, and Encoder architectures to use the parameters generated in the INR file.
"""
import warnings
from typing import Any

 # PyTorch Main Libraries

import torch
from torch import Tensor
import utils_local
import torch.nn as nn

from modules.ICN import ICN

 # Set PyTorch Device for Hardware Acceleration
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
device = utils_local.setDevice(device, deviceUnavailFail, verbose=False)
torch.device(device)
#-----------------------------------------------
# Hyperparameters
encoderDropoutProb = 0
attentionDropoutProb = 0
classifierDropoutProb = 0
kernelSizeEnc = 1
#-----------------------------------------------
# Step 1: Implement the encoder to transform the INR into a latent embedding which is then fed into the classifier model.
class Encoder(nn.Module):
    def __init__(self, inputDim: int, hiddenDims: list[int], outputDim: int) -> None:
        super().__init__()
        layers = []

        for i in range(len(hiddenDims)):
            inCh = inputDim if i == 0 else hiddenDims[i-1]  # Size of input features
            outCh = hiddenDims[i]
            layers.append(nn.Conv1d(inCh, outCh, kernelSizeEnc))
            layers.append(nn.BatchNorm1d(outCh))
            layers.append(nn.ReLU())

        layers.append(nn.Conv1d(hiddenDims[-1], outputDim, kernelSizeEnc))
        self.layers = nn.Sequential(*layers)
        self.embedDim = outputDim

    def forward(self, x: Tensor) -> Tensor:
        xChannelsFirst = torch.transpose(x, 2, 1) # (2052, 512) convolve one neuron at a time
        x = self.layers(xChannelsFirst)
        x, _ = torch.max(x, 2)
        return x
#------------------------------------------------------------------------------------------------------------------------------
# Step 2: Improved Encoder Architecture - Multi-Branch DeepSet with Global Attention
# Code for PSWE adapted from here: https://github.com/navid-naderi/PSWE/blob/main/pswe.py

class PSWE(nn.Module):
    """
    Uses a pooling based on the sliced-Wasserstein distance to calculate a learned pool. 
    Input is of the form (batch, in_features, samples) and output is of the form (batch, out_features)
    """
    def __init__(self, in_features, out_features, samples):
        super(PSWE, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.samples = samples

        # Create the reference matrix of size (samples, out_features)
        ref = torch.linspace(-1, 1, samples).unsqueeze(1).repeat(1, out_features)
        self.referenceMatrix = nn.Parameter(ref)

        # Slicer weights of size (out_features, in_features) (eg: 1024, 1024)
        self.theta = nn.utils.weight_norm(nn.Linear(in_features, out_features, bias=False)) # Decouples the weight tensor into direction (v) and magnitude (v)
        nn.init.normal_(self.theta.weight_v) # Normalizes the direction tensor
        self.theta.weight_g_data = torch.ones_like(self.theta.weight_g.data, requires_grad=False) # Initialize it to all ones, the magnitude is not learnable.

        # Create the weight matrix of size (out_features, saples)
        self.weight = nn.Parameter(torch.zeros(out_features, samples))
        nn.init.xavier_uniform_(self.weight)

        # NOW: 
        # reference matrix is a trainable parameter of dimension (samples=512, out=1024)
        # slicer (theta) is split into its magnitude and direction, and it has dimension (out=1024, in=1024)
        # weight matrix is a trainable parameter of dimension (out=1024, samples=512)


    def get_slice(self, x:Tensor) -> Tensor:
        """
        Slices samples from distribution X ~ P_X
        Input: B x samples x in_features tensor
        """
        return self.theta(x)
        # Note: This basically forward propagates the (B, samples, in) tensor through the (out, in) slicer 

    def forward(self, x:Tensor) -> Tensor:
        '''
        Calculates the GSW beween two emperical distributions
        Input: B * in_features * samples tensor (notice the permutation, this is for continuity from the batchnorm)
        Output: weighted_embeddins: B * out_features tensor
        '''
        # (B, 1024, 512)
        # (B, 512, 1024)
        x = torch.permute(x, (0, 2, 1)) # Now the shape of x is (B, samples, in_features)
        B, samples, in_features = x.shape
        xSlices = self.get_slice(x) # xslices is obtained by forward passing (B, samples, in ) through theta = (out, in), to get (B, samples, out)
        xSlicesSorted, Xind = torch.sort(xSlices, dim=1) # Sort by samples, shape is still (B, samples, out)
        Rslices = self.referenceMatrix.expand(xSlicesSorted.shape) # Expand the reference CDF so it has B batch dimensions, so Rslices (B, samples, out) now
        _, Rind = torch.sort(Rslices, dim=1) # Sort by samples, use the indices only so indices has shape (B, samples, out) that contain the indices of the values in sorted in ascending order

        # IMPORTANT: This is the wasserstein calculation. It has to align the sliced eye emperical CDF with the sorted reference eye before subtracting it, and gather does that 
        # For each value, it looks at the maximum neuron in the reference in that output dimension, replaces it with the current value. i.e. column stays the same, but row changes to the value of the index in the reference.

        embeddings = (Rslices - torch.gather(xSlicesSorted, dim=1, index=Rind)).permute(0, 2, 1) # shape (B, out, samples)

        w = self.weight.unsqueeze(0).repeat(B, 1, 1) # shape (B, out, samples)
        weighted_embeddings = (w * embeddings).sum(-1) # Shape (B, out)
        return weighted_embeddings

# Simple Global Attention Pooling
class AttentionPooler(nn.Module):
    def __init__(self, intermEmbedDim):
        super(AttentionPooler, self).__init__()
        """
        Small feedforward attention network to pool embeddings of size (B, intermEmbedDim, hiddenNeurons) to (B, intermEmbedDim)
        Assume for all shapes below that intermEmbedDim = 1024, hiddenNeurons = 512 for the sake of clarity.
        """
        self.intermEmbedDim = intermEmbedDim
        self.attentionFFN = nn.Sequential(
                nn.Conv1d(intermEmbedDim, intermEmbedDim // 2, kernel_size=1), # (B, C=1024, L=512) --> (B, C=512, L=512)
                nn.BatchNorm1d(intermEmbedDim // 2),
                nn.GELU(),
                nn.Dropout1d(p=attentionDropoutProb),
                nn.Conv1d(intermEmbedDim//2, 1, kernel_size=1), # (B, 512, 512) --> (B, 1, 512)
            )
    def forward(self, x):
        logits = self.attentionFFN(x)
        logits_scaled = logits / ((self.intermEmbedDim // 2) ** 0.5) # divide by the sqrt of in_channels into conv1D before the softmax to keep variance constant
        weights = torch.nn.functional.softmax(logits_scaled, dim=-1)
        pooled = torch.bmm(x, weights.transpose(1, 2)) # (B, 1024, 512) * (B, 512, 1) = B, 1024, 1
        pooled = pooled.squeeze(-1) # (B, 1024)
        return pooled

class TopKAveragePooler(nn.Module):
    """
    Top-K average pooling that sorts the pooling dimension by L2 activation magnitude and only average pools the top-k of them.
    This pooling method is useful for subtle, high-frequency features that are washed out by average pooling and for which max pool is too aggressive.
    """

    def __init__(self, k: int):
        super().__init__()
        super().__init__()
        self.k = k

    def forward(self, x):
        """
        Input: (B, preEmbedDim, hiddenNeurons) or (B, preEmbedDim, hiddenLayers) which will be generically referred to as (b, c, l)
        Pooling happens along dim = 2 (neuron/layer dimension)
        """
        assert x.shape[-1] >= self.k, f"Expected at least k ({self.k}) elements along dim -1 for sampling top-K pooling, got only {x.shape[-1]}"
        # Calculate the magnitude of the feature map along dim = 2
        L2mags = torch.sum(x ** 2, dim=1, keepdim=False) # (b, l)
        sortIndices = torch.argsort(L2mags, dim=1, descending=True)[:, torch.newaxis, :self.k].expand(-1, x.shape[1], -1) # (b, c, k)
        # Apply the sortIndices to extract the updated feature map from x
        xUpdated = torch.gather(x, dim=2, index=sortIndices)
        return torch.mean(xUpdated, dim=2, keepdim=False) # (b, c)

class MeanAndSTDPooler(nn.Module):
    """
    Pooling method that collapses a sequence of neurons or hidden layers for all features using standard mean pooling, but also adds the standard deviation of each feature on.
    Input: (B, finalEmbedDim, hiddenNeurons) or (B, preEmbedDim, hiddenLayers) which will be generically referred to as (b, c, l)
    Pooling happens along l dimension. The standard deviations are added on along the c dimension to form (b, 2c)
    """
    def __init__(self):
        super().__init__()
        pass

    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        # Input shape: (b, c, l)
        meanPoolFeatures = torch.mean(x, dim=2, keepdim=False) # (b, c)
        stdFeatures = torch.std(x, dim=2, unbiased=False, keepdim=False) # (b, c)
        # Stack the mean and standard deviation to double the output feature channel
        return torch.cat([meanPoolFeatures, stdFeatures], dim=1)



class DeepSetEncoder(nn.Module):
    """
    TRIAL 2A: CROSS-LAYER CONVOLUTION WITH SLICED-WASSERSTEIN EMBEDDING

    The PointNet architecture (DeepSet) is a fantastic choice because it is engineered to work on unordered sets of points (neurons in our case) and maintain permutation invariance.
    The layers are treated separately to isolate semantic representations: layer 1 (Gabor like features) vs layer 4 (more complex eye pathology).
    Architecture described below. Please see the paper for the diagram. 

    Notation: Let:
        - l: Number of INR hidden layers
        - w: width of each linear layer in the INR
        - r: Number of rows of each incoming* parameter tensor (r = 2w when SIREN and Gauss layers are stacked row-wise; otherwise r = w)
        - c: Number of columns of each incoming parameter tensor: c = w + 1
        - b: batch size
        - e: embeddingDims
    *: incoming: row and column refer to the axial orientation of the tensors coming in. They can be permuted for processing, but will still be referred to with the letters r and c only.
    See comments in self.forward() for clarity

    INPUT: x.shape = (b, l, r, c)
    OUTPUT: a.shape = (b, e)
    
    """
    @staticmethod
    def normFactory(method, channelDims):
        if method == "batch":
            return nn.BatchNorm1d(channelDims)
        elif method == "instance":
            return nn.InstanceNorm1d(channelDims, affine=True, track_running_stats=False)
        elif method in ("none", "null"):
            return nn.Identity()
        else:
            warnings.warn(f"Unknown norm method: {method}. Normalization will not be applied.")
            return nn.Identity()

    @staticmethod
    def poolFactory(method, channelDims, hiddenNeurons, poolingDimIndex=2):
        if method == "globalMax":
            maxPoolLayer = nn.AdaptiveMaxPool1d(1)
            flatLayer = nn.Flatten(start_dim=1)
            return [maxPoolLayer, flatLayer]
        elif method == "globalAverage":
            avgPoolLayer = nn.AdaptiveAvgPool1d(1)
            flatLayer = nn.Flatten(start_dim=1)
            return [avgPoolLayer, flatLayer]
        elif method == "PSWE":
            return [PSWE(channelDims, channelDims, hiddenNeurons)]
        elif method == "attention":
            return [AttentionPooler(channelDims)]
        elif method[0] == "topK":
            return [TopKAveragePooler(method[1])]
        elif method == "meanAndStd":
            return [MeanAndSTDPooler()]
        else:
            raise ValueError(f"Unknown pooling method encountered in pooling factory: {method}")

    def __init__(self, hiddenRows:int, hiddenColumns:int, hiddenLayers:int, branchHiddenDims:list[int], embeddingDims:int, pool:tuple=("globalMax", "globalMax"), compression="one-shot", preEmbedDim=None, fusedPath=None, normType:str="instance") -> None:
        """
        Initializes the DeepSet encoder for the INRs.
        :param hiddenRows: Number of weights along inputted rows of each INR layer.
        :param hiddenCols: Number of weights along inputted columns of rows of each INR layer.
        :param hiddenLayers: Depth of INR MLP.
        :param branchHiddenDims: List of abstract dimensions for each layer's shared MLP
        :param embeddingDims: Dimension of latent space/embedding space.
        :param pool: globalMax, globalAverage, PSWE, attention - type of pooling for embeddings.
        :param compression: After the shared MLP has been applied, either one-shot pooling or staggered pooling can be applied.
        :param preEmbedDim: If compression is staggered, the output features of shared MLP will be preEmbedDim, and the layer fusion 1D Conv will convert it via :param fusedPath into :param embeddingDims
        :param normType: batch or instance norm
        """
        # --------------------------------------------------------------------------------------------------------------
        super().__init__()
        # Step 1: Representation Invariant checks + set input/output dims for the branch network
        if compression == "staggered":
            assert preEmbedDim is not None and fusedPath is not None, "With compression type == staggered, expected preEmbedDim and fusedPath kwargs into DeepSetEncoder.__init__()"
            assert len(fusedPath) == hiddenLayers - 2, f"Expected fusedPath to have h - 2 = {hiddenLayers} - 2 = {hiddenLayers - 2} dims, got {len(fusedPath)} dims instead."
            branchOutputDims = preEmbedDim
        elif compression == "one-shot":
            branchOutputDims = embeddingDims
        else:
            raise ValueError(f"Unknown compression type: {compression}")
        branchInputDims = hiddenColumns
        # --------------------------------------------------------------------------------------------------------------
        # Step 2: Build the contracting network
        # Conv1D channel dimension: c --> branchHiddenDims[0] --> ... branchHiddenDims[-1] ---> branchOutputDims
        # Conv1D sequence dimension: r --> r --> ... (kernel size = 1, does not change)
        # NOTE: (b, l, r, c) --> unbind (b, r, c) --> permute to put c in dim 1, as Conv1D expects channel dim to be dim 1 --> (b, c, r)
        self.allLayersContracting = []
        for h in range(hiddenLayers):
            # First hidden layer
            contracting: Any = [nn.Conv1d(branchInputDims, branchHiddenDims[0], kernel_size=1),
                           self.normFactory(normType, branchHiddenDims[0]),
                           nn.ReLU()]
            # Remaining hidden layers
            for i in range(len(branchHiddenDims) - 1):
                contracting.extend([
                    nn.Conv1d(branchHiddenDims[i], branchHiddenDims[i + 1], kernel_size=1), # Linear layer
                                   self.normFactory(normType, branchHiddenDims[i + 1]),   # normalization
                    nn.ReLU(),                                                         # output
                    nn.Dropout(p=encoderDropoutProb)                                         # dropout to mitigate overfitting
                ])
            # Output layer
            contracting.append(
                nn.Conv1d(branchHiddenDims[-1], branchOutputDims, kernel_size=1),
            )
            # Pooler
            contracting.extend(
                self.poolFactory(pool[0], branchOutputDims, hiddenRows, 2)
            )
            # Assign it to process exactly one hidden layer. Each hidden layer gets its own contracting network.
            self.allLayersContracting.append(nn.Sequential(*contracting))
        self.allLayersContracting = nn.ModuleList(self.allLayersContracting)
        # --------------------------------------------------------------------------------------------------------------
        # Step 4: But the layer compressor: either one-shot (max pooling) or staggered
        layerCompressor = []
        if compression == "staggered":
            compressorInput = preEmbedDim
            compressorHidden = fusedPath
            compressorOutput = embeddingDims

            # First hidden layer
            layerCompressor.extend([
                nn.Conv1d(compressorInput, compressorHidden[0], kernel_size=2),
                self.normFactory(normType, compressorHidden[0]),
                nn.ReLU()
            ])
            # Remaining hidden layers
            for i in range(len(compressorHidden) - 1):
                layerCompressor.extend([
                    nn.Conv1d(compressorHidden[i], compressorHidden[i + 1], kernel_size=2),
                    self.normFactory(normType, compressorHidden[i + 1]),
                    nn.ReLU()
                ])
            # Output layer
            layerCompressor.extend([
                nn.Conv1d(compressorHidden[-1], compressorOutput, kernel_size=2),
                nn.ReLU(),
                nn.Flatten(start_dim=1)
            ])
            self.compressor = nn.Sequential(*layerCompressor)
        elif compression == "one-shot":
            # feature dimension coming in must be e = embeddingDims. Look at line 200 --> branchOutputDims = embeddingDims
            # size must be (b, e, l) --> (b, e)
            self.compressor = nn.Sequential(*self.poolFactory(pool[1], embeddingDims, hiddenLayers, 2))
        # --------------------------------------------------------------------------------------------------------------
        # Step 5: Finally, include a layerNorm for the embeddings
        self.embedLayerNorm = nn.LayerNorm(embeddingDims)

    def forward(self, x:Tensor) -> Tensor:
        """
        x.shape: (b, l, r, c)
        out.shape: (b, e)
        To be consistent with pyTorch conventions, we have permuted dimensions within the forward phase instead of asking the user to transpose the input
        """
        # feature dimension is dim = 1. Reshape so that c sits at dim = 1
        x = torch.permute(x, dims=(0, 1, 3, 2))  # (b, l, c, r)
        # Step 1: Apply contracting path for each hidden layer
        branchedNetOut = []
        for h, thisHiddenLayer in enumerate(torch.unbind(x, dim=1)):
            layerOutPooled = self.allLayersContracting[h](thisHiddenLayer) # (b, branchOutputDims)
            branchedNetOut.append(layerOutPooled)
        # Step 2: Stack the branched network's outputs for each layer
        branchedNetOut = torch.stack(branchedNetOut, dim=2)           # (b, branchOutputDims, l)
        # Step 3: Apply the layer compressor
        latentEmbeddings = self.embedLayerNorm(self.compressor(branchedNetOut))  # (b, e)
        return latentEmbeddings
#---------------------------------------------------------------
# Step 2: Implement the classification layer: variant one - using fully-connected networks.
class FCClassifier(nn.Module):
    def __init__(self, hiddenDims:list[int], numClasses:int, outputLogits=True):
        super(FCClassifier, self).__init__()
        
        layers = []
        if len(hiddenDims) > 1:
            for i in range(len(hiddenDims) - 1):    # Number of hidden layers
                layers.append(nn.Linear(hiddenDims[i], hiddenDims[i+1], bias=True))  # W[i].shape = (hiddenDims[i + 1], hiddenDims[i]) b[i].shape = (hiddenDims[i + 1],) (xWt + b)
                # layers.append(nn.BatchNorm1d(hiddenDims[i+1]))    # Batch Normalize the output
                layers.append(nn.ReLU())                          # relu activation for hidden layers
                layers.append(nn.Dropout(p=classifierDropoutProb))

        layers.append(nn.Linear(hiddenDims[-1], numClasses))

        if not outputLogits:
            layers.append(torch.nn.Softmax(dim=-1))
        self.net = nn.Sequential(*layers)

    # Define the forward propagation function
    def forward(self, x:Tensor) -> Tensor:
        return self.net(x)
#-----------------------------------------------
# Linear Probing to identify if the encoder's embeddings are learning anything useful
class ProbeClassifier(nn.Module):
    def __init__(self, hiddenDims:list[int], numClasses:int):
        super(ProbeClassifier, self).__init__()

        layers = []
        if len(hiddenDims) > 1:
            for i in range(len(hiddenDims) - 1):
                layers.append(nn.Linear(hiddenDims[i], hiddenDims[i + 1]))
        layers.append(nn.Linear(hiddenDims[-1], numClasses))
        self.net = nn.Sequential(*layers)
        print(self.net)
    def forward(self, x:Tensor) -> Tensor:
        return self.net(x)
#-------------------------------------------------------------------------------------
# Build a custom wrapper for our encoder and classifier
"""
Methods to define for the custom wrapper:
1. forward() -> compose the encoder and classifier's operations
2. state_dict() -> yields a combined ordered dict containing the encoder's and classifier's weights
3. load_state_dict() -> streamline loading using dict to hold both encoder and classifier's weights=
"""
class DownstreamModel(nn.Module):
    """
    Composition of encoder and classifier for simplified interface during training and evaluation phase.
    """

    def __init__(self, encoderModel: DeepSetEncoder | Encoder | ICN, classifierModel: FCClassifier | ProbeClassifier):
        super(DownstreamModel, self).__init__()
        self.encoderModel = encoderModel
        self.classifierModel = classifierModel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifierModel(self.encoderModel(x))

    def state_dict(self, **kwargs):
        weights = {
            "encoderWeights": self.encoderModel.state_dict(),
            "classifierWeights": self.classifierModel.state_dict()
        }
        # Don't need other features from parent method, discard that logic.
        return weights

    def load_state_dict(self, state_dict: dict, **kwargs):
        self.encoderModel.load_state_dict(state_dict["encoderWeights"])
        self.classifierModel.load_state_dict(state_dict["classifierWeights"])





