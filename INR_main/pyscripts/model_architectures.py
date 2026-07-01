 # Stage 3 and Stage 4: Cataract vs Healthy Binary Classifier

"""
This file implements the classes FCClassifier, CNNClassifier, and Encoder architectures to use the parameters generated in the INR file.
"""
# PyTorch Main Libraries

import torch
from torch import Tensor
import utils_local
import torch.nn as nn

# Set PyTorch Device for Hardware Acceleration
# Set PyTorch Device for Hardware Acceleration - This has been planned out with redundancy on the HPC cluster.
device = 'cuda'                 # 'cpu', 'cuda', 'xla', or 'mps'.
deviceUnavailFail = False
device = utils_local.setDevice(device, deviceUnavailFail)
torch.device(device)
#-----------------------------------------------
# Hyperparameters
dropoutProb = 0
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
#---------------------------------------------------------------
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
        Slices sanples from distribution X ~ P_X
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
        self.attentionFFN = nn.Sequential(
                nn.Conv1d(intermEmbedDim, intermEmbedDim // 2, kernel_size=1), # (B, C=1024, L=512) --> (B, C=512, L=512)
                nn.BatchNorm1d(intermEmbedDim // 2),
                nn.GELU(),
                nn.Conv1d(intermEmbedDim//2, 1, kernel_size=1), # (B, 512, 512) --> (B, 1, 512)
                nn.Softmax(dim=2)
            )
    def forward(self, x):
        weights = self.attentionFFN(x)
        pooled = torch.bmm(x, weights.transpose(1, 2)) # (B, 1024, 512) * (B, 512, 1) = B, 1024, 1
        pooled = pooled.squeeze(-1) # (B, 1024)
        return pooled

class DeepSetEncoder(nn.Module):
    """
    TRIAL 2A: CROSS-LAYER CONVOLUTION WITH SLICED-WASSERSTEIN EMBEDDING
    
    We cannot convolve over the features/neurons of the INR weights, because they do not represent voxel space or a temporal sequence. 
    The PointNet architecture (DeepSet) is a fantastic choice because it is engineered to work on unrodered sets of points (neurons in our case) and maintain permutation invariance.
    The layers are treated separately to isoalte semantic representations: layer 1 (Gabor like features) vs layer 4 (more complex eye pathology). 
    Architecture described below. Please see the paper for the diagram. 
    
    INPUT: x.shape = (batch, hidden layers, number of Hidden layer Neurons, number of hidden layer neurons + bias if bias = true)
    OUTPUT: a.shape = (embeddingDims, )
    
    """
    def __init__(self, hiddenNeurons:int, hiddenLayers:int, branchHiddenDims:list[int], intermEmbedDim:int, lcrossHiddenDims:list[int], finalEmbeddingDim:int, pool:str="globalMax", bias:bool=True, batchNorm=True) -> None:
        """
        Initializes the DeepSet encoder for the INRs.
        :param hiddenNeurons: Number of neurons in the INR's hidden layers.
        :param hiddenLayers: Depth of INR MLP.
        :param branchHiddenDims: List of abstract dimensions for each layer's shared MLP (expanding path)
        :param intermEmbeddingDim: Output features for each layer's shared MLP.
        :param lcrossHiddenDims: List of abstract dimensions for layer-fused MLP (contracting path), should have length hiddenLayers - 2 (representation invariant)
        :param pool: type of pooling (globalMax, globalAverage, multi-Channel, average)
        :param bias: whether the INRs were trained with bias enabled
        """
        super().__init__()
        # Step 1: Construct the branched (per-layer) contracting path
        self.intermEmbedDim = intermEmbedDim
        self.hiddenLayers = hiddenLayers
        self.contractingNetwork = []
        self.pool = pool
        # Feature volume follows (hiddenNeurons + bias (if true), branchHiddenDims[0], ... branchHiddenDims[-1], inermEmbedDim)
        for h in range(hiddenLayers):
            contracting = []
            for i in range(len(branchHiddenDims)):
                if i == 0:
                    contracting.append(nn.Conv1d(hiddenNeurons + 1 if bias else hiddenNeurons, branchHiddenDims[i], 1)) # We have used Conv1D as an alternative to nn.linear, so as to avoid reshaping tensors everytime. 
                    # contracting.append(nn.Linear(hiddenNeurons + 1 if bias else hiddenNeurons, branchHiddenDims[i]))
                    if batchNorm:
                        contracting.append(nn.BatchNorm1d(branchHiddenDims[i]))
                    contracting.append(nn.ReLU())
                else:
                    contracting.append(nn.Conv1d(branchHiddenDims[i-1], branchHiddenDims[i], 1)) 
                    # contracting.append(nn.Linear(branchHiddenDims[i], branchHiddenDims[i+1]))
                    if batchNorm:
                        contracting.append(nn.BatchNorm1d(branchHiddenDims[i]))
                    contracting.append(nn.ReLU())
            contracting.append(nn.Conv1d(branchHiddenDims[-1], intermEmbedDim, 1))
            self.contractingNetwork.append(nn.Sequential(*contracting))
        # Step 2: Construct the cross-layer convolution path
        crossLayerConv = []
        if (len(lcrossHiddenDims) != hiddenLayers - 2):
            raise RuntimeError(f"Expected cross-layer convolution hidden dims to have length SIREN hidden layers - 2 = {hiddenLayers} - 2, got {len(lcrossHiddenDims)} instead for kernel_size = 2.")
        # Feature count follows (intermEmbeddingDim, lcrossHiddenDims[0], ..., lcrossHiddenDims[-1], finalEmbeddingDim)
        # If we are using dual pool, then the intermediate embedding dimension is twice that of specified.
        # eg: 1024 from attention, 1024 from max, so 2048 => allPooled.shape = (B, 2048)
        if len(lcrossHiddenDims)  == 0:
            # If hidden layers == 2, then the entire crossConv idea breaks down, since only one conv step is needed to go from intermEmbedDim to finalEmbedding dim.
            # Result of this is the below for loop and last append head are invalid.
            # Instead:
            # 1) Conv1D
            # 2) relu
            # 3) batchNorm over finalEmbedding dimensions
            crossLayerConv.append(nn.Conv1d(intermEmbedDim * 2 if pool[0:4] == "Dual" else intermEmbedDim, finalEmbeddingDim, 2))
            crossLayerConv.append(nn.ReLU())
            crossLayerConv.append(nn.BatchNorm1d(finalEmbeddingDim))
        else:
            for i in range(len(lcrossHiddenDims)):
                if i == 0:
                    crossLayerConv.append(nn.Conv1d(intermEmbedDim * 2 if pool[0:4] == "Dual" else intermEmbedDim, lcrossHiddenDims[0], 2))
                    crossLayerConv.append(nn.ReLU())
                else:
                    crossLayerConv.append(nn.Conv1d(lcrossHiddenDims[i - 1], lcrossHiddenDims[i], 2))
                    crossLayerConv.append(nn.ReLU())
                crossLayerConv.append(nn.BatchNorm1d(lcrossHiddenDims[i])) # BatchNorm over output dims, regardless of whether the input is intermEmbed or a hidden dim

            crossLayerConv.append(nn.Conv1d(lcrossHiddenDims[-1], finalEmbeddingDim, 2))
        self.contractingNetworkFinal = nn.ModuleList(self.contractingNetwork)
        self.expandingNetwork = nn.Sequential(*crossLayerConv)
        # option 1
        self.InstanceNormLayer = nn.InstanceNorm1d(1, affine=True) # Different from BatchNorm - instance norm does across L dim (so per b, per channel). We want the 512 latent features to be normalized, so that is the L dim, and the "num_features" dim is 1.
        # option 2
        self.LayerNormLayer = nn.LayerNorm(finalEmbeddingDim)
        self.PSWEPooler = PSWE(intermEmbedDim, intermEmbedDim, hiddenNeurons)
        self.AttentionPooler = AttentionPooler(intermEmbedDim)

    def forward(self, x:Tensor) -> Tensor:
        """
        Expects x in the form (batchSize, number of neurons, number of neurons + bias (optional) as specified above). 
        To be consistent with pyTorch conventions, we have permuted dimensions within the forward phase instead of asking the user to transpose the input
        """
        # First reshape (b, 4, 512, 513) to (b, 4, 513, 512), since we are convolving across channels=input connections, that is the nn.linear behavior that Conv1D is intended to replicate.
        # Progression: (b, 512, 513) -> (b, 513, 512) -> (b, 1024, 512) -> (b, 1024)
        x = torch.permute(x, (0, 1, 3, 2))
        fusedActivations = []
        # Apply contracting path
        for i, thisHiddenLayer in enumerate(torch.unbind(x, dim=1)):
            all = self.contractingNetworkFinal[i](thisHiddenLayer)
            # Shape of output is (b, 1024, 512)
            # Pool across dimension 2 (neurons) to get a single (1024,) vector per layer
            if self.pool == "globalMax":
                allPooled, _ = torch.max(all, dim=2)
            elif self.pool == "globalAverage":
                allPooled = torch.mean(all, dim=2)
            elif self.pool == "PSWE":
                allPooled = self.PSWEPooler(all)
            elif self.pool == "Attention":
                allPooled = self.AttentionPooler(all)
            elif self.pool == "DualMax":
                # ATTENTION produces a (B, 1024) vector
                # max pool produces another (B, 1024) vector
                # concatenate them into (B, 2048)
                pool1 , _ = torch.max(all, dim=2)
                pool2 = self.AttentionPooler(all)
                allPooled = torch.cat([pool1, pool2], dim=1)
            elif self.pool == "DualAverage":
                pool1 = torch.mean(all, dim=2)
                pool2 = self.AttentionPooler(all)
                allPooled = torch.cat([pool1, pool2], dim=1)
                # IMPORTANT: for these dual pooling methods, the intermediate embedding dimension is automatically doubled inside the crossLayer conv declarations.

            # Shape of output is (b, intermEmbedDim) (assume intermEmbedDim is 1024 for further shape chasing)
            fusedActivations.append(allPooled)
        # Concatenate along SEQUENCE dimension
        fusedActivations = torch.stack(fusedActivations, dim=2)
        # Now, fusedActivations has shape (b, 1024, 4)
        # Apply expanding path
        embed = self.expandingNetwork(fusedActivations)
        # Now, the embedding has shape (b, 512, 1)
        # Instance normalize it. The input to instance norm is (b, 1, 512). It will calculate the mean and variance for each sample across the 512 latent features.
        # DO not use layer norm, we want to keep track of the global mean and variance across the training data.
        # EITHER (32, 1, 512) option 1 in notebook or (32, 512, 1) option 2 LayerNorm in notebook.
        # For both layerNorm and instance norm the 512 dimension is the last one
        embed = embed.permute(0, 2, 1)
        # option 1
        # embed = self.instanceNormLayer(embed)
        # option 2
        embed = self.LayerNormLayer(embed)
        # Output is still (32, 1, 512)
        embed = embed.squeeze(1)
        return embed
#---------------------------------------------------------------
# Step 2: Implement the classification layer: variant one - using fully-connected networks.
class FCClassifier(nn.Module):
    def __init__(self, hiddenDims:list[int], numClasses:int, outputLogits=True):
        super(FCClassifier, self).__init__()
        
        layers = []
        if len(hiddenDims) > 1:
            for i in range(len(hiddenDims) - 1):    # Number of hidden layers
                layers.append(nn.Linear(hiddenDims[i], hiddenDims[i+1], bias=True))  # W[i].shape = (hiddenDims[i + 1], hiddenDims[i]) b[i].shape = (hiddenDims[i + 1],) (xWt + b)
                layers.append(nn.BatchNorm1d(hiddenDims[i+1]))    # Batch Normalize the output
                layers.append(nn.ReLU())                          # relu activation for hidden layers
                layers.append(nn.Dropout(p=dropoutProb))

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
        hiddenDims.append(numClasses)
        print(hiddenDims)
        layers = []
        for i in range(len(hiddenDims) - 1):
            layers.append(nn.Linear(hiddenDims[i], hiddenDims[i + 1]))
        self.net = nn.Sequential(*layers)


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

    def __init__(self, encoderModel: DeepSetEncoder | Encoder, classifierModel: FCClassifier | ProbeClassifier):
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

    def train(self, **kwargs):
        self.encoderModel.train()
        self.classifierModel.train()

    def eval(self, **kwargs):
        self.encoderModel.eval()
        self.classifierModel.eval()





