<h1>Towards Resolution Agnostic Eye Condition Detection from Color Fundus Photographs </h1>
<p>Hayagreev Jeyandran<sup>1</sup>, Matthias Wilms<sup>2</sup><br>
<sup>1</sup><a href="mailto:hayagjey@umich.edu">hayagjey@umich.edu</a><br>
<sup>2</sup><a href="mailto:wilms@umich.edu">wilms@umich.edu</a><br>
***

This repo contains the codebase for our research project. Following is a basic overview of the important directories and files inside them.

- INR_storage: Native-resolution eye-image dataset, reconstruction files, and sampled dataset paths held in serialized format.
    - `baseline_db`: pkl binaries used to train the test EfficientNet and RetFound baselines. The span of this directory are the corresponding low res images of the subset of high res images used to train the INRs.
    - `high_res_data`: train, test, and cross-validation images, 24-bit RGB, native resolutions. 
    - `high_res_INR_db`: model state dicts and reconstructions for the high res data. Please note that the entire high res dataset was not reconstructed due to computational constraints, rather, a balanced subset contained in the pkl binaries has been reconstructed and ordered according to an `INR_index`. 
    - `low_res_data`: train, test, and cross-validation images, 24-bit RGB, center cropped and scaled down to 224 x 224.
    - `low_res_INR_db`: model state dicts and reconstructions for the low res data. INRs have been fitted to all images, not a subset. 
    - `journal_data_high_resolution.zip`: Zip file with the same contents as `high_res_data`
- INR_main: This is the main codebase containing all experiments, results, and source files. No data lives in this script.
    - `requirements.txt` contains all the pip libraries that will be needed to reproduce our results.
        > Please use `pip install -r requirements.txt` to install all of these libraries. Please use Python 3.14+ and Pip 25.3+ for maximum compatability.
    - CONCLUDED EXPERIMENTS: All finalized results to date, starting from the INR MLP architecture, to the average eye initialization, and the LR function. 
    - `<assetsType>_assets/` Training and Testing Data from the INR fitting process (*stage 1*) as well as the encoder and classifier process (*stage2*). The directories are intuitive to understand; we have not included a nested description of each of the subdirectories and files. Please reach out to us if you have questions regarding any of the metrics or plots you see.
    - `sample_visualizer` is the directory that stores metrics and optionally, model weights and reconstructions so the assetsDir above is not modified when experimenting with the architecture, the dataset, and the hyperparameters. This directory will be cleaned as we will consolidate the results of all of our experiments in assetsDir. Feel free to use this as you need.
        > WARNING: Not using the visualizer mode when making tenative changes will permanently overwrite previously generated results living in the root of assetsDir. You can enable visualizer mode in both INR.py and train_encoder+classifier.py using the following global variable:
            `isVisualizer = True`
        > We recognize that this organization is complex. To assist the user, directory reads/writes have been abstracted away inside of `utils_local.py`. It is designed to account for the fact that the user will likely want both the INRs and classifiers to be trained in visualizer mode. For example, if the visualizer option is enabled in the INR, the results are written to `sample_visualizer/INR`. Now, the module that trains the encoder and classifier will also have to be used with the visualizer option to use the results produced by the visualizer INR.
    - pyscripts: Python source files. These can either be run from `./../execute.sh`, specifying the file name and any notes associated with the run, or directly by passing the file name to the Python binary.
        - `dataset_generator`: Used to produce the pickle files seen inside of `INR_storage`. Interface usage examples and comments available inside of the INR file.
        - `INR.py`: Fetches the dataset from dbDir, trains INRs on all images with support for GPU parallel processing. Writes PSNR and MSE metrics to either assetsDir or visualizer, depending on the settings used.
        - `INR_grid_search_laplacian`: Hyperparameter optimization on low res images to maximize weighted SSIM and PSNR loss.
        - `INR_repair.py`: Re-train specific images for which the LR function did not extrapolate well; this usually happens for low resolution images where the epoch spans the whole image and our learning rate function returns a slightly larger learning rate than optimal.
        - `model_architectures.py`: CRITICAL - Encoder and classifier pyTorch architectures.
        - `train_encoder+classifier.py`: Trains downstream encoder + classifier, fetches model state dicts from either the assetsDir or `sample_visualizer/INR`. Also includes validation loss monitoring, early stopping, evaluation, and writes classification metrics to assetsDir or `sample_visualizer/classifier`. 
        - `utils_local.py`: Helper modules. Several of these are used throughout the project. Please consult the docstrings in the file for detailed guidance. 
        - `sharpness_analysis.py`: Compares the INRs and the original images for clarity. Helpful for debugging instance INRs by modifying the file path, but we will probably move this into `utils_local.py`.
        - `modules/`: INR architectures. SIREN, WIRE, Gauss, etc. Please do not modify. Only use the interface in a similar manner to inside of `INR.py` where MLPs are instantiated with $\omega$ and $\sigma$ passed in, as demonstrated inside `INR.py`. 
- **.gitattributes* specifies all binary file extensions (.pth, .pkl, images, pdfs) to be tracked by Git LFS. These files don't need to be stored along with the codebase. Moreover, some baseline .pth files exceed 100 MiB, thus git will block them unless this change is made.
***

Link to our work: [pending] <br>
Link to the UROP poster: [Google Drive](https://drive.google.com/file/d/1UWnwijiztH4IEgdqpRrL4zZGMkUu-yW0/view?usp=drive_link)

*** 

### Hardware Requirements
- INR training is very compute-intensive on high-res images, similar to fine-tuning a language model. 
- As such, we have enabled several optimizations in our script that allow the INRs to be fitted in under a minute, and the classifier to be trained in under 10 minutes depending on the architecture.
- For fitting INRs, we **strongly recommend** that you use a dedicated GPU that is CUDA compatible. We have not tested this on CPU nodes and suspect that it might take 30+ mins to fit a single 2K by 2K image on the CPU. 
- For fitting the classifier, we **recommend** that you use a dedicated GPU. Apple MPS hardware (M-series neural engine/GPU) is also fine. 
- Here is a description of our hardware setup:
 > CPU: Intel(R) Core(TM) Ultra 7 265K <br>
 > Memory: 128 GiB DDR5 RAM, 4 x 32 GiB <br>
 > GPU: NVIDIA RTX 6000 Pro Blackwell Enterprise Edition, 96 GiB <br>
 > Storage: 1 TB NVMe <br>
- Some experiments were run using the Great Lakes Research Computing Cluster at the University of Michigan. The resource configurations can be found in the individual _.sh_ files submitted to the SLURM scheduling interface, which are clearly marked.
    - For example, for high resolution INRs refit on Great Lakes, the SLURM commands are located in INR_main/executable_scripts
    - Initial work with low resolution INRs was done on the great lakes cluster, but the SLURM scripts were not preserved. If you want more information on this, please see [the SOTA paper linked here](https://mgetit.lib.umich.edu/link_router/index/155186254)
  


 
