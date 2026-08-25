#!/usr/bin/env python
from typing import Any

import torch

from . import AbstractINRNetwork
from torch import nn
from . import gauss
from . import siren
from . import neuronLocalizationRBF
import numpy as np


class RealWIRELayer(nn.Module):
    """
    Gabor wavelet nonlinearity for implicit neural representations
    Only real (cosine) part is computed here
    Hyperparameters:
    1. omega (omega_0): frequency of wavelet
    2. scale (s_0): wavelet decay region
    Computation:
    z_scale = scale * (W_scale * x + b_scale)
    z_omega = omega_0 * (W_omega * x + b_omega)
    a = cos(z_omega) * exp(-(scale)^2)
    Because this is an MFN and not a composition of activations, we do not need variance compensating initializations.

    If the RBF kernel is enabled, then the activations for each neuron are gated by a gaussian RBF with a learned mean and learned spread for each neuron.
    """

    def __init__(self, in_features, out_features, is_first, s_0, omega_0, RBFKernelSetup, bias=True, hyperparams_trainable=False, rngSeed=42):
        super().__init__()
        self.sineLayer = siren.SineLayer(in_features, out_features, omega_0, is_first, init_weights=False, bias=bias, hyperparams_trainable=hyperparams_trainable, rngSeed=rngSeed)
        self.gaussLayer = gauss.GaussLayer(in_features, out_features, s_0, bias=bias, hyperparams_trainable=hyperparams_trainable)

        if hyperparams_trainable:
            self.omega_0 = nn.Parameter(torch.tensor(self.omega_0))
            self.s_0 = nn.Parameter(torch.tensor(self.s_0))

        if RBFKernelSetup["use"]:
            self.RBFKernel = neuronLocalizationRBF.RBFKernel(out_features, anisotropic=RBFKernelSetup["anisotropic"], trainable=RBFKernelSetup["trainable"])
        else:
            self.RBFKernel = None


    def forward(self, coords: torch.Tensor) -> tuple[Any, Any] | torch.Tensor:
        activation = self.gaussLayer(coords) * self.sineLayer(coords, act='cosine')
        if self.RBFKernel is not None:
            # return self.RBFKernel() * activation, activation # TODO: Remove return tuple, just for skip connections test
            return self.RBFKernel() * activation
        else:
            return activation

class ComplexWIRELayer(nn.Module):
    """
    Gabor wavelet nonlinearity for implicit neural representations
    Both orthogonal components are computed here
    Hyperparameters:
    1. omega (omega_0): frequency of wavelet
    2. scale (s_0): wavelet decay region
    Computation:
    - A single linear layer of complex dtype is set to process preactivations
    - output is exp(j*omega_0 * preactivations - (s_0 * preactivations)^2)
    (where j is the imaginary unit)
    If the RBF kernel is enabled, then the activations for each neuron are gated by a gaussian RBF with a learned mean and learned spread for each neuron.
    """

    def __init__(self, in_features, out_features, is_first, s_0, omega_0, RBFKernelSetup, bias=True, hyperparams_trainable=False, rngSeed=42):
        super().__init__()
        # Parameter rngSeed is legacy and meant for RealWIRELayer. Not used here but included as kwarg to keep ctor signature the same for both types of wavelet layers.
        self.omega_0 = omega_0
        self.s_0 = s_0
        self.is_first = is_first
        self.in_features = in_features
        self.out_features = out_features

        # First layer does not introduce imaginary axes
        if self.is_first:
            dtype = torch.float32
        else:
            dtype = torch.cfloat

        self.linear = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
        # Set hyperparameters to be trainable
        if hyperparams_trainable:
            self.omega_0 = nn.Parameter(torch.tensor(self.omega_0))
            self.s_0 = nn.Parameter(torch.tensor(self.s_0))

        # Set up the RBF kernel
        if RBFKernelSetup["use"]:
            self.RBFKernel = neuronLocalizationRBF.RBFKernel(out_features, anisotropic=RBFKernelSetup["anisotropic"], trainable=RBFKernelSetup["trainable"])
        else:
            self.RBFKernel = None

    def forward(self, coords):
        lin = self.linear(coords)
        omega = self.omega_0 * lin
        scale = self.s_0 * lin
        if self.RBFKernel is not None:
            return self.RBFKernel() * torch.exp(1j * omega - scale.abs().square())
        else:
            return torch.exp(1j * omega - scale.abs().square())


class INR(AbstractINRNetwork):
    """
    INR coordinate network for Real and Complex Wavelet layers
    kwargs:
    - in_features: number of features input to the INR network
    - out_features: number of output dimensions of the signal
    - hidden_features: width of hidden layers
    - hidden_layers: number of hidden layers of that width
    - outermost_linear: whether the activation is applied to the last layer
    - RBFKernelSetup: the RBF kernel initialization dictionary, containing use, anisotropic, and trainable as keys.
    - bias: if the linear layers should contain bias terms
    - complex: if this boolean is set to true, then complex wire will be used, which projects features onto the imaginary axis in the hidden layers.
    - rngSeed: Seed to initialize the weights of the model
    hyperparameters:
    - s_0: sequence of length (hidden_layers + 1) if not outermost_linear else (hidden_layers + 2)
    - w_0: sequence of length (hidden_layers + 1) if not outermost_linear else (hidden_layers + 2)
    - hyperparameters_trainable: whether the hyperparameters should be adjusted during backprop
    initialization behavior:
    - prior_path: None if you want to train from scratch. else specify a prior path.
    """
    def __init__(self, **kwargs):
        try:
            # Check if the required kwargs are present
            self.in_features = kwargs["in_features"]
            self.out_features = kwargs["out_features"]
            self.hidden_features = kwargs["hidden_features"]
            self.hidden_layers = kwargs["hidden_layers"]
            self.outermost_linear = kwargs["outermost_linear"]
            self.RBFKernelSetup = kwargs["RBFKernelSetup"]
            # Check sub-keys of RBF dictionary
            try:
                _ = self.RBFKernelSetup["use"] and self.RBFKernelSetup["anisotropic"] and self.RBFKernelSetup["trainable"]
            except KeyError as e:
                raise KeyError(f"Missing keys in RBF Setup dict: {e}")
            self.bias = kwargs["bias"]
            self.complex = kwargs["complex"]
            self.rngSeed = kwargs["rngSeed"]
            self.s_0 = kwargs["s_0"]
            self.omega_0 = kwargs["w_0"]
            self.hyperparameters_trainable = kwargs["hyperparameters_trainable"]
            super().__init__(kwargs["prior_path"])
        except KeyError as e:
            print(f"\033[31mError: {e}\nPlease ensure required parameters are declared in kwargs:\n{self.__class__.__doc__}\033[0m")
            exit(1)
        else:
            # All the keyword arguments are present, continue with initialization
            if self.complex:
                self.nonlin = ComplexWIRELayer
                self.hidden_features = int(self.hidden_features/np.sqrt(2)) # scale by sqrt(2) to keep weight footprint constant
            else:
                self.nonlin = RealWIRELayer

        # Check hyperparameters: if they are scheduled or single
        if isinstance(self.omega_0, (list, tuple, set, np.ndarray, torch.Tensor)):
            assert (len(self.omega_0) == self.hidden_layers + 1 if self.outermost_linear else len(
                self.omega_0) == self.hidden_layers + 2), "Inconsistent omega_0 schedule entries."
        else:
            # Manually make an array of hyperparameters to ease initialization for both non-scheduled and scheduled cases
            self.omega_0 = [self.omega_0] * (self.hidden_layers + 1) if self.outermost_linear else [self.omega_0] * (
                        self.hidden_layers + 2)

        if isinstance(self.s_0, (list, tuple, set, np.ndarray, torch.Tensor)):
            assert (len(self.s_0) == self.hidden_layers + 1 if self.outermost_linear else len(
                self.s_0) == self.hidden_layers + 2), "Inconsistent s_0 schedule entries."
        else:
            # Manually make an array of hyperparameters to ease initialization for both non-scheduled and scheduled cases
            self.s_0 = [self.s_0] * (self.hidden_layers + 1) if self.outermost_linear else [self.s_0] * (
                        self.hidden_layers + 2)

        net = []

        # First layer
        net.append(self.nonlin(
            self.in_features,
            self.hidden_features,
            True,
            self.s_0[0],
            self.omega_0[0],
            self.RBFKernelSetup,
            bias=self.bias,
            hyperparams_trainable=self.hyperparameters_trainable,
            rngSeed=self.rngSeed
        ))

        # Hidden layers

        for thisLayer in range(self.hidden_layers):
            net.append(self.nonlin(
                self.hidden_features,
                self.hidden_features,
                False,
                self.s_0[thisLayer + 1],
                self.omega_0[thisLayer + 1],
                self.RBFKernelSetup,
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
                dtype=torch.cfloat if self.complex else torch.float32
            ))
        else:
            net.append(self.nonlin(
                self.hidden_features,
                self.out_features,
                False,
                self.s_0[-1],
                self.omega_0[-1],
                self.RBFKernelSetup,
                bias=self.bias,
                hyperparams_trainable=self.hyperparameters_trainable,
                rngSeed=self.rngSeed
            ))

        self.net = nn.Sequential(*net)

        # Set up and register forward hooks for activation scaling
        self.scaleFactor = nn.Parameter(torch.full((self.hidden_layers + 1, ), 3.75), requires_grad=True)
        def getHook(layerIdx):
            def hook(module, inTensor, outTensor):
                return outTensor * self.scaleFactor[layerIdx]
            return hook
        for i, layer in enumerate(self.net):
            if isinstance(layer, RealWIRELayer):
                # Attach the hook that scales by the appropriate scale factor
                layer.register_forward_hook(getHook(i))



        # Load the state dict of prior if available
        super().load_from_prior()


    def init_coords(self, coordsIn):
        """
        If the RBF kernel is in use inside the wire layer, it needs to update its internal coordinates state every epoch and image.
        Every image: because H, W, change, so does the interpolation density of the coords.
        Every epoch: startPointer/endPointer logic, reshuffling, etc., changes the coords processed per epoch.
        This function passes the epoch's coordinates down to the RBF kernel model.
        """

        for thisModule in self.net.modules():
            if isinstance(thisModule, neuronLocalizationRBF.RBFKernel):
                # Invoke the change image resolution method for each module
                thisModule.init_coords(coordsIn)

    @torch.no_grad()
    def init_weights_wrapper(self, imageGrad):
        """
        Calculates the data-aware initialization ONCE, and clones it across all
        depth layers to guarantee spatial alignment of the RBF gates.
        """
        shared_mu = None
        shared_gamma = None

        for thisModule in self.net.modules():
            if isinstance(thisModule, neuronLocalizationRBF.RBFKernel):
                # Only sample the Scharr gradients for the very first layer
                if shared_mu is None:
                    shared_mu, shared_gamma = thisModule.init_weights(thisModule.d, thisModule.anisotropic, imageGrad)

                # Force all layers to perfectly align with the first layer's geometry
                thisModule.mu.copy_(shared_mu)
                thisModule.gamma.copy_(shared_gamma)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # Forward pass 1: direct inference, no skip connections or intermediate scaling
        output = self.net(coords)
        if self.complex:
            return torch.real(output)
        else:
            return output
        # Forward pass 2: Skip connections test
        # TODO: remove, skip connections test
        prevLayerGatedAct = coords
        incomingSkipAct1 = None
        incomingSkipAct2 = None
        for i in range(len(self.net)):
            if i == 0:
                prevLayerGatedAct, _ = self.net[i](prevLayerGatedAct)
            if i == 1:
                prevLayerGatedAct, incomingSkipAct1 = self.net[i](prevLayerGatedAct)
            if i == 2:
                prevLayerGatedAct, incomingSkipAct2 = self.net[i](prevLayerGatedAct)
            if i == 3:
                prevLayerGatedAct, _ = self.net[i](prevLayerGatedAct)
            if i == 4:
                prevLayerGatedAct, _ = self.net[i](prevLayerGatedAct)
                prevLayerGatedAct += self.skipWeight * incomingSkipAct1
            if i == 5:
                prevLayerGatedAct = self.net[i](prevLayerGatedAct)

        return prevLayerGatedAct