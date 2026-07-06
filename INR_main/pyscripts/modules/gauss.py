#!/usr/bin/env python
import torch
from torch import nn
import numpy as np
from pathlib import Path

class GaussLayer(nn.Module):
    """
    Gaussian Non-linearity for INR networks
    Hyperparameters:
    1. scale (s0): a higher scale compacts the activation region.
    Computation:
    z = Wx + b
    a = exp(-(s0 * z)^2)
    """

    def __init__(self, in_features, out_features, s_0, bias=True, hyperparams_trainable=False):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        if hyperparams_trainable:
            self.s_0 = torch.tensor(s_0, dtype=torch.float32)
            self.s_0 = nn.Parameter(self.s_0)
        else:
            self.s_0 = s_0

    def forward(self, x: torch.Tensor):
        preactivations = self.linear(x)
        activations = torch.exp(-(self.s_0 * preactivations) ** 2)
        return activations


class INR(nn.Module):
    """
    INR coordinate network for Gaussian Layer
    kwargs:
    - in_features: number of features input to the INR network
    - out_features: number of output dimensions of the signal
    - hidden_features: width of hidden layers
    - hidden_layers: number of hidden layers of that width
    - outermost_linear: whether the activation is applied to the last layer
    - bias: if the linear layers should contain bias terms
    - complex: if this boolean is set to true, then the dtype of the outermost layer will be torch.cfloat
    hyperparameters:
    - s_0: sequence of length (hidden_layers + 1) if not outermost_linear else (hidden_layers + 2)
    - hyperparameters_trainable: whether the hyperparameters should be adjusted during backprop
    intiialization behavior:
    - prior_path: None if you want to train from scratch. else specify a prior path.
    """

    def __init__(self, **kwargs):
        super.__init__()
        try:
            # Check if the required kwargs are present
            self.in_features = kwargs["in_features"]
            self.out_features = kwargs["out_features"]
            self.hidden_features = kwargs["hidden_features"]
            self.hidden_layers = kwargs["hidden_layers"]
            self.outermost_linear = kwargs["outermost_linear"]
            self.bias = kwargs["bias"]
            self.complex = kwargs["complex"]
            self.s_0 = kwargs["s_0"]
            self.hyperparameters_trainable = kwargs["hyperparameters_trainable"]
            self.prior_path = kwargs["prior_path"]
        except KeyError:
            print(f"Error: Please ensure required parameters are declared in kwargs:\n {self.__class__.__doc__}")
        else:
            # All the keyword arguments are present, continue with initialization
            self.nonlin = GaussLayer
        
        # Check hyperparameters: if they are scheduled or single
        if isinstance(self.s_0, (list, tuple, set, np.ndarray, torch.Tensor)): 
            assert (len(self.s_0) == self.hidden_layers + 1 if self.outermost_linear else len(self.s_0) == self.hidden_layers + 2), "Inconsistent s_0 schedule entries."
        else:
            # Manually make an array of hyperparameters to ease initialization for both non-scheduled and scheduled cases
            self.s_0 = [self.s_0] * (self.hidden_layers + 1) if self.outermost_linear else [self.s_0] * (self.hidden_layers + 2)
        
        net = []

        # First layer

        net.append(self.nonlin(self.in_features, self.hidden_features, self.s_0[0], bias=self.bias, hyperparams_trainable=self.hyperparameters_trainable))

        # Hidden layers

        for thisLayer in range(self.hidden_layers):
            net.append(self.nonlin(
                self.hidden_features, 
                self.hidden_features,
                self.s_0[thisLayer + 1], 
                bias=self.bias,
                hyperparams_trainable=self.hyperparameters_trainable
            ))
        
        # Final layer

        if self.outermost_linear:
            net.append(nn.linear(
                self.hidden_features, 
                self.out_features, 
                bias=self.bias,
                dtype=torch.cfloat if self.complex else torch.float32
            ))
        else:
            net.append(self.nonlin(
                self.hidden_features, 
                self.out_features, 
                self.s_0[-1], 
                bias=self.bias, 
                hyperparams_trainable=self.hyperparameters_trainable
            ))
        
        self.net = nn.Sequential(*net)

         # Load the state dict of prior if available
        if self.prior_path is not None:
            assert Path(self.prior_path).is_file(), f"Invalid prior path: {self.prior_path}"
            prior_state_dict = torch.load(self.prior_path)
            self.load_state_dict(prior_state_dict)
            # If you encounter a mapping error here, ensure you re-train the prior on the correct device

    def forward(self, coords: torch.Tensor) -> torch.tensor:
        return self.net(coords)