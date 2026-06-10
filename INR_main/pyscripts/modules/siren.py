#!/usr/bin/env python

import pdb
import math

import numpy as np

import torch
from torch import nn

from .utils import build_montage, normalize
    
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

    def __init__(self, in_features, out_features, bias=True, is_first=False, omega:torch.Tensor=torch.tensor(30.0), init_weights=True, omega0_trainable=False):
        super().__init__()
        # Make omega_0 a trainable parameter, it's value will be adjusted during gradient descent.
        if omega0_trainable:
            self.omega = nn.Parameter(omega)
        else:
            self.omega = omega

        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.inFeatures = in_features
        self.outFeatures = out_features

        if init_weights:
            # Weights initialized with the initial value of omega_0
            self.init_weights()
    
    def init_weights(self):
        # Permutation Invariance: All INRs must start from the same weights so independent training runs converge to the same final state for the given image.
        # Otherwise, the weight space is governed by noise from the uniform initialization process.
        # Set all possible seeds before initialization
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        np.random.seed(42)
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.inFeatures,
                                             1 / self.inFeatures)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.inFeatures) / self.omega,
                                             np.sqrt(6 / self.inFeatures) / self.omega)
        
    def forward(self, inTensor):
        return torch.sin(self.omega * self.linear(inTensor))

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
class INR(nn.Module):
    def __init__(self, in_features, hidden_features, 
                 hidden_layers, 
                 out_features, outermost_linear=True,
                 first_omega_0=30.0, hidden_omega0=30.0, last_omega_0=30.0, scale=10.0,
                 pos_encode=False, sidelength=512, fn_samples=None,
                 use_nyquist=True, prior_path=None, omega0_trainable=False):
        super().__init__()
        self.nonlin = SineLayer
        self.inputAndHiddenOmegas= torch.linspace(first_omega_0, last_omega_0, hidden_layers + 1) # +1 because L hidden_layers and one more input layer from (x, y) --> sinusoid output.
        self.net = []
        # Append First layer: coordinate to multidimensional sinusoidal wave in latent space
        self.net.append(self.nonlin(in_features, hidden_features, is_first=True, omega=self.inputAndHiddenOmegas[0], omega0_trainable=omega0_trainable))
        # Append the hidden layers
        for i in range(hidden_layers):
            self.net.append(self.nonlin(hidden_features, hidden_features, omega=self.inputAndHiddenOmegas[i + 1], omega0_trainable=omega0_trainable))
        # Add the outermost later
        if outermost_linear:
            dtype = torch.float
            final_linear = nn.Linear(hidden_features,
                                     out_features,
                                     dtype=dtype)
            # Initialize weights for the output layer
            with torch.no_grad():
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                np.random.seed(42)
                const = np.sqrt(6/hidden_features)/self.inputAndHiddenOmegas[-1].item()
                final_linear.weight.uniform_(-const, const)
                    
            self.net.append(final_linear)
        else:
            # If we're designating the last layer as a SIREN layer, we need to extrapolate and decide what the omega will be for that layer.
            outputSIRENOmega = 2 * self.inputAndHiddenOmegas[-1] - self.inputAndHiddenOmegas[-2] # (diff + last omega = last omega - last_but_one omega + last_omega = 2 * last omega - last_but_one omega)
            self.net.append(self.nonlin(hidden_features, out_features, omega=outputSIRENOmega, omega0_trainable=omega0_trainable))
        
        self.net = nn.Sequential(*self.net)

        if prior_path is not None:
            # Initialize the weights with the prior. 
            prior = torch.load(prior_path)
            self.load_state_dict(prior)
    
    def forward(self, coords):
        output = self.net(coords)
        return output
  