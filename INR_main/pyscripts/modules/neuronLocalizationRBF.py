# This file implements the gaussian RBF Kernel designed to localize neuron localizations in coordinate space.
import torch
from torch import nn

class RBFKernel(nn.Module):
    """
    RBF Kernel designed to gate INR MLP activations
    The kernel consists of learned mean and spread parameters for each neuron.
    The module computes the 2D distance to the learned mean, normalizes it using the learned spread, and applies a gaussian PDF function to the sum of squared distances.

    Parameters for initialization:
    W (int): width of the image (dim = 1, horizontal)
    H (int): height of the image (dim = 0, vertical)
    d (int): Output dimension of hidden layer
    anisotropic (bool): if True, separate spread parameters will be used for each direction. If not, a single spread parameter will be used (1-isotropic)
    trainable (bool, default True): decides whether the mean and spread parameters and trainable or not
    """

    @staticmethod
    def genCoordinates(W, H) -> torch.Tensor:
        """
        Generates normalized coordinate tensors for initializing the kernel.
        """
        xFlat = torch.linspace(-1, 1, W) # (W, )
        yFlat = torch.linspace(-1, 1, H) # (H, )
        xMesh, yMesh = torch.meshgrid([xFlat, yFlat], indexing="xy") # (H, W), (H, W)
        # flatten them again (row major form)
        xMesh = xMesh.flatten(-1, 1) # (H * W, 1)
        yMesh = yMesh.flatten(-1, 1) # (H * W, 1)
        # Stack them into the final coordinate tensor
        coords = torch.cat((xMesh, yMesh), dim=1)[torch.newaxis, ...] # (1, W * H , 2)
        return coords

    @staticmethod
    def init_weights(d, anisotropic:bool) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Initializes the center (mu) and spread (gamma) parameters for the RBF.
        - mu is pulled from a uniform distribution between [-1, 1]
        - gamma is pulled from a gaussian distribution
        """

        mu = torch.rand(1, 1, 2, d) # mu_x and mu_y for d neurons along dim=3
        if anisotropic:
            # Need 2 gammas for 2 directions (x and y)
            gamma = torch.randn(1, 1, 2, d)
        else:
            gamma = torch.randn(1, 1, 1, d)

        return mu, gamma

    def __init__(self, W: int, H: int, d: int, anisotropic: bool=True, trainable:bool=True):
        super().__init__()
        self.perNeuronCoords = self.genCoordinates(W, H)    # (1, W * H, 2) for a single neuron (needs to be broadcasted d times along dim = 3)
        # Ensure it is moved to cuda by registering it in the buffer.
        self.register_buffer('coords', self.perNeuronCoords, persistent=False)

        self.mu, self.gamma = self.init_weights(d, anisotropic)
        self.anisotropic = anisotropic

        # Make the parameters trainable if needed
        if trainable:
            self.mu = nn.Parameter(self.mu, requires_grad=True)
            self.gamma = nn.Parameter(self.gamma, requires_grad=True)
        else:
            # If they are not instantiated as parameters, register them in the module buffer so they are handled properly.
            self.register_buffer('mu', self.mu, persistent=True)
            self.register_buffer('gamma', self.gamma, persistent=True)

    def forward(self) -> torch.Tensor:
        # The forward method does not expect any parameters: it starts from the static lookup table
        """
        "input" (i.e. coords) (1, H * W, 2)
        step 1: calculate the squared norm to the mean along each dimension
        step 2: scale that norm by gamma in each dimension (broadcast for 1-isotropic)
        step 3: apply exponential to the scaled squared norms
        """
        scaledL2 = self.gamma * ((self.perNeuronCoords.unsqueeze(-1) - self.mu) ** 2)  # (1, H * W, 2, d) squared distances to mu in each dimension, scaled by gamma
        basis = torch.sum(scaledL2, dim=2, keepdim=False) # (1, H * W, d)
        gate = torch.exp(-basis)

        return gate



