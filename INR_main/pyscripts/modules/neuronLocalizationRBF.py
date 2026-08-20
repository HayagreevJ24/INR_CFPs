# This file implements the gaussian RBF Kernel designed to localize neuron localizations in coordinate space.
import math
import torch
from torch import nn


class RBFKernel(nn.Module):
    """
    RBF Kernel designed to gate INR MLP activations
    The kernel consists of learned mean and spread parameters for each neuron.
    The module computes the 2D distance to the learned mean, normalizes it using the learned spread, and applies a gaussian PDF function to the sum of squared distances.

    Parameters for initialization:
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
        xMesh = xMesh.reshape(-1, 1) # (H * W, 1)
        yMesh = yMesh.reshape(-1, 1) # (H * W, 1)
        # Stack them into the final coordinate tensor
        coords = torch.cat((xMesh, yMesh), dim=1)[torch.newaxis, ...] # (1, W * H , 2)
        return coords


    def init_weights(self, d, anisotropic:bool, imageGrad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Initializes the center (mu) and spread (gamma) parameters for the RBF.
        - mu is initialized in a grid normalized grid of dimensions sqrt(d), sqrt(d), which scales to patchify the larger image space.
        (This type of init for mu ensures that the centers don't cluster around 0, which is what would happen when mu is pulled from a uniform distribution)
        - gamma is pulled from a gaussian distribution
        """

        mu_init_type = "dynamic" # dynamic uses the image gradients, center inits all to zero, meshgrid inits all to [-1, 1]^2

        # Find the dimensions of the neuron coordinate grid (neuronPatches), dW and dH
        dW = d
        dH = 1
        for i in range(math.isqrt(d), 0, -1):
            if d % i == 0:
                dW = i
                dH = d // i
                break
        # Initialize mu directly from the coordinate grid

        if mu_init_type == "meshgrid":
            mu = self.genCoordinates(dW, dH) # (1, d, 2)
        elif mu_init_type == "center":
            mu = torch.zeros(1, d, 2)
        else:
            # dynamic initialization
            # grad has shape (1, H * W, 2) containing dx, dy for images
            imageSize = int(imageGrad.shape[1] ** 0.5) # eg: 4258
            coords = self.genCoordinates(imageSize, imageSize) # (1, W * H, 2)
            grad_norm = torch.linalg.norm(imageGrad, dim=-1, keepdim=False).squeeze(0) # (H * W)
            grad_pdf = grad_norm/grad_norm.sum()

            """
            1. Choose d indices (with or without replacement from the probability distribution), grad_pdf, 
            2. Read off those d indices from coords, like this: coords[:, indices, :]
            3. Those indices will become the mu init location
            """
            # need mu of size (1, d, 2)
            sampled_indices = torch.multinomial(grad_pdf, d, grad_pdf.numel() < d)
            mu = coords[:, sampled_indices, :] # (1, d, 2)

        mu = torch.permute(mu, (0, 2, 1)).unsqueeze(0).contiguous() # (1, 1, 2, d) mu_x and mu_y for d neurons along dim = 3
        if anisotropic:
            # Need 2 gammas for 2 directions (x and y)
            gamma = torch.full((1, 1, 2, d), fill_value=7.5)
        else:
            gamma = torch.full((1, 1, 1, d), fill_value=7.5)

        return mu, gamma

    def init_coords(self, coordsIn: torch.Tensor) -> None:
        """"
        Method used to reinitialize self.perNeuronCoords for each image.
        """
        self.perNeuronCoords = coordsIn
        # Move it to the device retroactively
        self.perNeuronCoords = self.perNeuronCoords.to(device=self.mu.device)


    def __init__(self, d: int, anisotropic: bool=True, trainable:bool=True):
        super().__init__()

        self.perNeuronCoords = None # This is initialized using self.init_coords, the helper function. The helper function is also called for each new image.
        # Ensure it is moved to cuda by registering it in the buffer.
        self.register_buffer('coords', self.perNeuronCoords, persistent=False)

        self.mu, self.gamma = self.init_weights(d, anisotropic)
        self.anisotropic = anisotropic

        # Make the parameters trainable if needed
        if trainable:
            self.mu = nn.Parameter(self.mu, requires_grad=True)
            self.gamma = nn.Parameter(self.gamma, requires_grad=False)
        else:
            # If they are not instantiated as parameters, register them in the module buffer so they are handled properly.
            self.register_buffer('mu', self.mu, persistent=True)
            self.register_buffer('gamma', self.gamma, persistent=True)

    def forward(self) -> torch.Tensor:
        # The forward method does not expect any parameters: it starts from the static lookup table
        """
        "input" (i.e. coords) (1, maxPoints, 2)
        step 1: calculate the squared norm to the mean along each dimension
        step 2: scale that norm by gamma in each dimension (broadcast for 1-isotropic)
        step 3: apply exponential to the scaled squared norms
        """
        scaledL2 = (self.gamma ** 2) * ((self.perNeuronCoords.unsqueeze(-1) - self.mu) ** 2)  # (1, maxPoints, 2, d) squared distances to mu in each dimension, scaled by gamma ** 2
        basis = torch.sum(scaledL2, dim=2, keepdim=False) # (1, maxPoints, d)
        gate = torch.exp(-basis)

        return gate



