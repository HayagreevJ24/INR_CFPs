# INR_low_res Directory Structure

Note: This directory is not on the turbo server. It can be accessed via the login node. 
1. Log into the greatlakes server using `[NAME]@greatlakes.arc-ts.umich.edu`. 
2. Run `cd ~/INR_low_res`. 

Do not store large files, such as image data, models, and reconstructions here. For low access speeds, use the `turbo` volume to store it. 

*  classifier_assets and INR_assets contain
    - error logs
    - loss curves
    - the classifier and encoder state dictionaries
    - metrics logs
* classifier_assets_visualizer and INR_db_visualizer store metrics, error logs, loss curves, **and models** when each stage is run in visualizer mode. 
* modules implements the INR model classes on PyTorch for different loss functions (eg: gauss, inverse linear, SIREN) and helper utilities.
* pyscripts contains all the program code which trains, tests, and optimizes the INR and encoder + classifier model stages.
* shell_scripts contains all the scripts for job submission to the Great Lakes compute nodes, and any output logs returned by the compute server.
* venv is the Python 3.13 Virtual Environment with all the required packages.
***
## PyTorch/Tensorflow Install Instructions for HPC
- We want the PyTorch and Tensorflow environments to use the CUDA and CuDNN modules provided by HPC, so follow the special setup instructions in torch_setup.sh. **DO NOT JUST RUN `pip install torch`** 
or similar for torchaudio, torchvision, tensorflow, keras, etc.
***

Author: Hayagreev Jeyandran (hayagjey@umich.edu)