#!/usr/bin/env python

import numpy as np
import torch
from torch import nn
from . import AbstractINRNetwork


class SineLayer(nn.Module):
    '''
        See paper sec. 3.2, final paragraph, and supplement Sec. 1.5 for
        discussion of omega_0.
    
        If is_first=True, omega_0 is a frequency factor which simply multiplies
        the activations before the nonlinearity. Different signals may require
        different omega_0 in the first layer - this is a hyperparameter.
    
        If is_first=False, then the weights will be divided by omega_0 so as to
        keep the magnitude of activations constant, but boost gradients to the
        weight matrix (see supplement Sec. 1.5)

        Update: Using MedFuncta omega scheduling scheme.
    '''

    def __init__(self, in_features, out_features, omega_0, is_first, init_weights=True, bias=True, hyperparams_trainable=False, rngSeed=42):
        super().__init__()
        if hyperparams_trainable:
            self.omega_0 = nn.Parameter(torch.tensor(omega_0, dtype=torch.float32))
        else:
            self.omega_0 = omega_0
        
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.in_features = in_features
        self.out_features = out_features
        self.rngSeed = rngSeed

        if init_weights:
            # Weights initialized with the initial value of omega_0
            self.init_weights()
    
        
    def init_weights(self):
        # Permutation Invariance: All INRs must start from the same weights so independent training runs converge to the same final state for the given image.
        # Otherwise, the weight space is governed by noise from the uniform initialization process.
        # Set all possible seeds before initialization
        torch.manual_seed(self.rngSeed)
        torch.cuda.manual_seed_all(self.rngSeed)
        np.random.seed(self.rngSeed)
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features,
                                             1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                             np.sqrt(6 / self.in_features) / self.omega_0)
    
    def forward(self, coords, act='sine'):
        if act == "sine":
            return torch.sin(self.omega_0 * self.linear(coords))
        elif act == "cosine":
            return torch.cos(self.omega_0 * self.linear(coords))
        else:
            raise ValueError("Invalid act: SIREN can take either \"sine\" or \"cosine\"")


    

class INR(AbstractINRNetwork):
    """
    INR coordinate network for Gaussian Layer
    kwargs:
    - in_features: number of features input to the INR network
    - out_features: number of output dimensions of the signal
    - hidden_features: width of hidden layers
    - hidden_layers: number of hidden layers of that width
    - outermost_linear: whether the activation is applied to the last layer
    - bias: if the linear layers should contain bias terms
    - rngSeed: Seed to initialize the weights of the model
    hyperparameters:
    - w_0: sequence of length (hidden_layers + 1) if not outermost_linear else (hidden_layers + 2)
    - hyperparameters_trainable: whether the hyperparameters should be adjusted during backprop
    Initialization behavior:
    - init_weights: initialize the weights of the SIREN layers with the preferred init from the paper (Sitzmann et.al.)
    - prior_path: either None or the path to the weight dictionary containing the prior's weights.
    """

    def __init__(self, **kwargs):
        try:
            # Check if the required kwargs are present
            self.in_features = kwargs["in_features"]
            self.out_features = kwargs["out_features"]
            self.hidden_features = kwargs["hidden_features"]
            self.hidden_layers = kwargs["hidden_layers"]
            self.outermost_linear = kwargs["outermost_linear"]
            self.bias = kwargs["bias"]
            self.rngSeed = kwargs["rngSeed"]
            self.omega_0 = kwargs["w_0"]
            self.hyperparameters_trainable = kwargs["hyperparameters_trainable"]
            self.init_weights = kwargs["init_weights"]
            super().__init__(kwargs["prior_path"])
        except KeyError as e:
            print(f"\033[31mError: {e}\nPlease ensure required parameters are declared in kwargs:\n{self.__class__.__doc__}\033[0m")
            exit(1)
        else:
            # All the keyword arguments are present, continue with initialization
            self.nonlin = SineLayer
        
         
        # Check hyperparameters: if they are scheduled or single
        if isinstance(self.omega_0, (list, tuple, set, np.ndarray, torch.Tensor)): 
            assert (len(self.omega_0) == self.hidden_layers + 1 if self.outermost_linear else len(self.omega_0) == self.hidden_layers + 2), "Inconsistent omega_0 schedule entries."
        else:
            # Manually make an array of hyperparameters to ease initialization for both non-scheduled and scheduled cases
            self.omega_0 = [self.omega_0] * (self.hidden_layers + 1) if self.outermost_linear else [self.omega_0] * (self.hidden_layers + 2)
        
        net = []

        # First layer
        net.append(self.nonlin(
            self.in_features, 
            self.hidden_features, 
            self.omega_0[0], 
            True, 
            self.init_weights,
            self.bias, 
            self.hyperparameters_trainable, 
            self.rngSeed
        ))

        # Hidden layers

        for thisLayer in range(self.hidden_layers):
            net.append(self.nonlin(
                self.hidden_features, 
                self.hidden_features,
                self.omega_0[thisLayer + 1], 
                False, 
                init_weights=self.init_weights, 
                bias=self.bias,
                hyperparams_trainable=self.hyperparameters_trainable, 
                rngSeed=self.rngSeed
            ))
        
        # Final layer
        if self.outermost_linear:
            net.append(nn.Linear(
                self.hidden_features, 
                self.out_features, 
                bias=self.bias,
            ))
        else:
            net.append(self.nonlin(
                self.hidden_features, 
                self.out_features, 
                self.omega_0[-1], 
                False, 
                init_weights=self.init_weights, 
                bias=self.bias, 
                hyperparams_trainable=self.hyperparameters_trainable, 
                rngSeed = self.rngSeed
            ))
        
        self.net = nn.Sequential(*net)


        # Load the state dict of prior if available
        super().load_from_prior()

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)