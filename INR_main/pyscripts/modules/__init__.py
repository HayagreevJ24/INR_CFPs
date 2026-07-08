#!/usr/bin/env python
import torch
from torch import nn
from pathlib import Path
from abc import abstractmethod, ABC


class AbstractINRNetwork(nn.Module, ABC):
    # This is an abstract class that all the INR network modules inherit from.
    # The common method is load_from_prior which is used for all of these activation functions.

    def __init__(self, prior_path, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if prior_path is not None:
            self.prior_path = Path(prior_path)
            assert self.prior_path.is_file(), f"Invalid prior weights file path: {self.prior_path}"
        else:
            self.prior_path = None

    def load_from_prior(self):
        if self.prior_path is not None:
            prior_weights = torch.load(self.prior_path, map_location=next(self.parameters()).device)
            prior_weights = {k.replace("_orig_mod.", ""): v for k, v in prior_weights.items()}
            self.load_state_dict(prior_weights)

    def reset_weights(self, stateDictObject):
        stateDictObject = {k.replace("_orig_mod.", ""): v for k, v in stateDictObject.items()}
        self.load_state_dict(stateDictObject)


    @abstractmethod
    def forward(self, coords: torch.Tensor):
        raise NotImplementedError


