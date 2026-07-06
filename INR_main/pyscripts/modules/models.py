#!/usr/bin/env python
# Master module coordinating all the INR network abstractions (SIREN, Gauss, WIRE, WIRE2D, reLU)
from . import gauss
from . import mfn
from . import relu
from . import siren
from . import wire
from . import wire2d

model_dict = {'gauss': gauss,
              'mfn': mfn,
              'relu': relu,
              'siren': siren,
              'wire': wire,
              'wire2d': wire2d}

def get_INR(nonlin, **kwargs):
    '''
    Function to get an instance of an INR network class.
    Inputs:
        nonlin: One of 'gauss', 'siren', 'wire', 'wire2d', 'relu', 'mfn', 'posenc'
        kwargs: The parameters required by each INR network. Please look at the files to determine the required kwargs.
    Outputs:
        Instance of chosen INR network class
    '''

    inr_mod = model_dict[nonlin]
    model = inr_mod.INR(**kwargs)

    return model

