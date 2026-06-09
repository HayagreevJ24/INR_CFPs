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
    '''
    
    def __init__(self, in_features, out_features, bias=True,
                 is_first=False, omega_0=30, scale=10.0, init_weights=True, omega0_trainable=False):
        super().__init__()
        # Make omega_0 a trainable parameter, it's value will be adjusted during gradient descent.
        if omega0_trainable:
            self.omega_0 = nn.Parameter(torch.tensor(float(omega_0), dtype=torch.float32))
        else:
            self.omega_0 = torch.tensor(float(omega_0), dtype=torch.float32)


        self.is_first = is_first
        
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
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
                self.linear.weight.uniform_(-1 / self.in_features, 
                                             1 / self.in_features)      
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0, 
                                             np.sqrt(6 / self.in_features) / self.omega_0)
        
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))
    
class INR(nn.Module):
    def __init__(self, in_features, hidden_features, 
                 hidden_layers, 
                 out_features, outermost_linear=True,
                 first_omega_0=30, hidden_omega_0=30., scale=10.0,
                 pos_encode=False, sidelength=512, fn_samples=None,
                 use_nyquist=True, prior_path=None, omega0_trainable=False):
        super().__init__()
        self.pos_encode = pos_encode
        self.nonlin = SineLayer
            
        self.net = []
        self.net.append(self.nonlin(in_features, hidden_features, 
                                  is_first=True, omega_0=first_omega_0,
                                  scale=scale, init_weights=True, omega0_trainable=omega0_trainable))

        for i in range(hidden_layers):
            self.net.append(self.nonlin(hidden_features, hidden_features, 
                                      is_first=False, omega_0=hidden_omega_0,
                                      scale=scale, init_weights=True, omega0_trainable=omega0_trainable))

        if outermost_linear:
            dtype = torch.float
            final_linear = nn.Linear(hidden_features,
                                     out_features,
                                     dtype=dtype)
            
            with torch.no_grad():
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                np.random.seed(42)
                const = np.sqrt(6/hidden_features)/max(hidden_omega_0, 1e-12)
                final_linear.weight.uniform_(-const, const)
                    
            self.net.append(final_linear)
        else:
            self.net.append(self.nonlin(hidden_features, out_features, 
                                      is_first=False, omega_0=hidden_omega_0,
                                      scale=scale, init_weights=True, omega0_trainable=omega0_trainable))
        
        self.net = nn.Sequential(*self.net)

        if prior_path is not None:
            # Initialize the weights with the prior. 
            prior = torch.load(prior_path)
            self.load_state_dict(prior)
    
    def forward(self, coords):
        if self.pos_encode:
            coords = self.positional_encoding(coords)
            
        output = self.net(coords)
                    
        return output
  