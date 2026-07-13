from torch import nn
from torch import Tensor
import torch

class DeepSetEncoder(nn.Module):
    """
    TRIAL 1: EARLY FUSION

    We cannot convolve over the features/neurons of the INR weights, because they do not represent voxel space or a temporal sequence. 
    The PointNet architecture (DeepSet) is a fantastic choice because it is engineered to work on unrodered sets of points (neurons in our case) and maintain permutation invariance.
    The layers are treated separately to isoalte semantic representations: layer 1 (Gabor like features) vs layer 4 (more complex eye pathology). 
    Architecture described below. Please see the paper for the diagram. 
    
    INPUT: x.shape = (batch, hidden layers, number of Hidden layer Neurons, number of hidden layer neurons + bias if bias = true)
    OUTPUT: a.shape = (embeddingDims, )
    
    """
    def __init__(self, hiddenNeurons:int, hiddenLayers:int, branchHiddenDims:list[int], intermEmbedDim:int, fuseHiddenDims:list[int], finalEmbeddingDim:int, pool:str="globalMax", bias:bool=True, batchNorm=True) -> None:
        """
        Initializes the DeepSet encoder for the INRs.
        :param hiddenNeurons: Number of neurons in the INR's hidden layers.
        :param hiddenLayers: Depth of INR MLP.
        :param branchHiddenDims: List of abstract dimensions for each layer's shared MLP (expanding path)
        :param intermEmbeddingDim: Output features for each layer's shared MLP.
        :param fuseHiddenDims: List of abstract dimensions for layer-fused MLP (contracting path)
        :param pool: type of pooling (globalMax, globalAverage, multi-Channel, average)
        :param bias: whether the INRs were trained with bias enabled
        """
        super().__init__()
        # Step 1: Construct the branched (per-layer) contracting path
        self.intermEmbedDim = intermEmbedDim
        self.contractingNetwork = []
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
        # Step 2: Construct the fused (all layers) expanding path
        expanding = []
        # Feature follows ((intermEmbedDim * hiddenLayers), fusedHiddenDims[0], ..., fusedHiddenDims[-1], finalEmbeddingDim)
        for i in range(len(fuseHiddenDims)):
            if i == 0:
                expanding.append(nn.Conv1d(intermEmbedDim * hiddenLayers, fuseHiddenDims[0], 1))
                if batchNorm:
                    expanding.append(nn.BatchNorm1d(fuseHiddenDims[0]))
                expanding.append(nn.ReLU())
            else:
                expanding.append(nn.Conv1d(fuseHiddenDims[i - 1], fuseHiddenDims[i], 1))
                if batchNorm:
                    expanding.append(nn.BatchNorm1d(fuseHiddenDims[i]))
                expanding.append(nn.ReLU())
        expanding.append(nn.Conv1d(fuseHiddenDims[-1], finalEmbeddingDim, 1))
        self.contractingNetworkFinal = nn.ModuleList(self.contractingNetwork)
        self.expandingNetwork = nn.Sequential(*expanding)

    def forward(self, x:Tensor) -> Tensor:
        """
        Expects x in the form (batchSize, number of neurons, number of neurons + bias (optional) as specified above). 
        To be consistent with pyTorch conventions, we have permuted dimensions within the forward phase instead of asking the user to transpose the input
        """
        # First reshape (b, 4, 512, 513) to (b, 4, 513, 512), since we are convolving across channels=input connections, that is the nn.linear behavior that Conv1D is intended to replicate.
        # Progression: (b, 512, 513) -> (b, 513, 512) -> (b, 1024, 512) -> (b, 1024)
        x = torch.permute(x, (0, 1, 3, 2))
        fusedActivations = torch.zeros((x.shape[0], self.intermEmbedDim)) # Shape (b, 1024)
        # Apply contracting path
        for i, thisHiddenLayer in enumerate(torch.unbind(x, dim=1)):
            all = self.contractingNetworkFinal[i](thisHiddenLayer)
            # Shape of output is (b, 1024, 512)
            # Pool across dimension 2 (neurons) to get a single (1024, ) vector per layer
            allPooled, _ = torch.max(all, dim=2)
            # Shape of output is (b, 1024)
            # Concatenate along feature dimension
            if i == 0:
                fusedActivations = allPooled
            else:
                fusedActivations = torch.cat((fusedActivations, allPooled), dim=1)
        # Now, fusedActivations has shape (b, 4096)
        fusedActivations = fusedActivations.unsqueeze(-1)
        # Apply expanding path
        embed = self.expandingNetwork(fusedActivations)
        embed = embed.squeeze(-1)
        # Now, the embedding has shape (b, 512)
        return embed
#---------------------------------------------------------------