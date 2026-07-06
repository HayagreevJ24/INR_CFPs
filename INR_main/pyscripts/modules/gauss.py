#!/usr/bin/env python
import torch
from torch import nn
import numpy as np

class GaussLayer(nn.Module):
    """
    Gaussian Non-linearity for INR networks
    Hyperparameters:
    1. scale (s0): a higher scale compacts the activation region.
    Computation:
    z = Wx + b
    a = exp(-(s0 * z)^2)
    """

    def __init__(self, in_features, out_features, omega_0, s_0, bias=True, hyperparams_trainable=False):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        if hyperparams_trainable:
            self.omega_0 = torch.tensor(omega_0, dtype=torch.float32)
            self.omega_0 = nn.Parameter(self.omega_0)
            self.s_0 = torch.tensor(s_0, dtype=torch.float32)
            self.s_0 = nn.Parameter(self.s_0)
        else:
            self.omega_0 = omega_0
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
    - omega_0: sequence of length (hidden_layers + 1) if not outermost_linear else (hidden_layers + 2)
    - s_0: same as omega_0
    - hyperparameters_trainable: whether the hyperparameters should be adjusted during backprop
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
            self.omega_0 = kwargs["omega_0"]
            self.s_0 = kwargs["s_0"]
            self.hyperparameters_trainable = kwargs["hyperparameters_trainable"]
        except KeyError:
            print(f"Error: Please ensure required parameters are declared in kwargs: {self.__class__.__doc__}")
        else:
            # All the keyword arguments are present, continue with initialization
            self.nonlin = GaussLayer
        
        # Check hyperparameters: if they are scheduled or single
        # omega_0
        if isinstance(self.omega_0, (list, tuple, set, np.ndarray, torch.Tensor)): 
            assert (len(self.omega_0) == self.hidden_layers + 1 if self.outermost_linear else len(self.omega_0) == self.hidden_layers + 2), "Inconsistent omega_0 schedule entries."
        else:
            # Manually make an array of hyperparameters to ease initialization for both non-scheduled and scheduled cases
            self.omega_0 = [self.omega_0] * (self.hidden_layers + 1) if self.outermost_linear else [self.omega_0] * (self.hidden_layers + 2)
        # s_0
        if isinstance(self.s_0, (list, tuple, set, np.ndarray, torch.Tensor)): 
            assert (len(self.s_0) == self.hidden_layers + 1 if self.outermost_linear else len(self.s_0) == self.hidden_layers + 2), "Inconsistent s_0 schedule entries."
        else:
            # Manually make an array of hyperparameters to ease initialization for both non-scheduled and scheduled cases
            self.omega_0 = [self.s_0] * (self.hidden_layers + 1) if self.outermost_linear else [self.s_0] * (self.hidden_layers + 2)
        
        net = []

        # First layer

        net.append(self.nonlin(self.in_features, self.hidden_features, self.omega_0[0], self.s_0[0], bias=self.bias, hyperparams_trainable=self.hyperparameters_trainable))

        # Hidden layers

        for thisLayer in range(self.hidden_layers):
            net.append(self.nonlin(
                self.hidden_features, 
                self.hidden_features, 
                self.omega_0[thisLayer + 1],
                self.s_0[thisLayer + 1], 
                bias=self.bias,
                hyperparams_trainable=self.hyperparameters_trainable
            ))
        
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
                self.omega_0[-1], 
                self.s_0[-1], 
                bias=self.bias, 
                hyperparams_trainable=self.hyperparameters_trainable
            ))
        
        self.net = nn.Sequential(*net)

    def forward(self, coords: torch.Tensor) -> torch.tensor:
        return self.net(coords)


    
        

            








class INR(nn.Module):
    def __init__(self, in_features,
                 hidden_features, hidden_layers, 
                 out_features,outermost_linear=True,
                 first_omega_0=30, hidden_omega_0=30., scale=10.0,
                 pos_encode=False, sidelength=512, fn_samples=None,
                 use_nyquist=True):
        super().__init__()
        self.pos_encode = pos_encode
        
        self.complex = False
        self.nonlin = GaussLayer
            
        self.net = []
        self.net.append(self.nonlin(in_features, hidden_features, 
                                  is_first=True, omega_0=first_omega_0,
                                  scale=scale))

        for i in range(hidden_layers):
            self.net.append(self.nonlin(hidden_features, hidden_features, 
                                      is_first=False, omega_0=hidden_omega_0,
                                      scale=scale))

        if outermost_linear:
            if self.complex:
                dtype = torch.cfloat
            else:
                dtype = torch.float
            final_linear = nn.Linear(hidden_features,
                                     out_features,
                                     dtype=dtype)
                        
            self.net.append(final_linear)
        else:
            self.net.append(self.nonlin(hidden_features, out_features, 
                                      is_first=False, omega_0=hidden_omega_0,
                                      scale=scale))
        
        self.net = nn.Sequential(*self.net)
    
    def forward(self, coords):
        output = self.net(coords)
                    
        return output