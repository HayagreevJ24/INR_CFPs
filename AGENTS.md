# AGENTS.md - INR Color Fundus Photographs Project

## Project Architecture

This research codebase implements **Implicit Neural Representations (INRs) for resolution-agnostic eye condition detection** from retinal images. The pipeline consists of three sequential stages:

1. **Stage 1 - INR Fitting**: Train INRs (neural networks) on individual eye images to encode high-frequency in subtle classes, like low-severity DR, while also capturing globally prevalent pathologies.
2. **Stage 2 - Encoding**: Extract INR parameters and compress them into latent embeddings via an Encoder
3. **Stage 3 - Classification**: Train classifiers on embeddings to detect eye conditions (AMD, Diabetic Retinopathy, Glaucoma, Cataracts, Myopia)
The encoder and classifier architectures are trained end to end. 

## Critical Developer Workflows

### Running INR Training
```bash
cd INR_main/pyscripts
python INR.py [--start_idx START] [--end_idx END]
```
- Operates in **visualizer mode** (default: `visualizer = True`) to avoid overwriting previous experiments
- When visualizer is OFF, results overwrite files in `{high,low}_res_assets/`
- GPU-required: Expects CUDA availability; falls back to CPU with warning
- Parallel processing available via `parallelProcessingCount` (default: 1, adjust by GPU memory)

### Running Classifier Training
```bash
cd INR_main/pyscripts
python train_encoder+classifier.py
```
- Requires INR models already fitted and stored in INR database
- Can use reconstructed images, INR weights, or activations as input (`nonBaselineOption` config)
- Includes early stopping, validation monitoring, and writes metrics/checkpoints to assets folder
- For baseline comparisons, set `baselines = True` to use EfficientNet B0 on original images

### HPC Cluster Execution (Great Lakes)
```bash
cd ~/INR_CFPs && sbatch INR_main/shellscripts/run_INRs.sh
```
- SLURM script splits dataset across 8 GPU nodes (array jobs)
- Uses `module load cuda/12.8.1 cudnn/12.8-v9.10.0` (DO NOT just `pip install torch`)
- SBATCH directives at script top control resource allocation

## File Path Abstraction Pattern

**Never hardcode paths.** Use `utils_local.getFilePath()` for consistency:

```python
# Import
import utils_local

# Get data root directory
data_root = utils_local.getFilePath("low", purpose="root", nodeType="local")

# Get INR model database
models_path = utils_local.getFilePath("high", stage="inr", purpose="DB", 
                                       DBsub="models", splitType="train")

# Get metrics output directory
metrics_path = utils_local.getFilePath("low", stage="classifier", purpose="metrics")
```

Parameters:
- `dataset`: "high" or "low" resolution
- `nodeType`: "local" (~/INR_CFPs relative) or "gl" (Great Lakes /nfs/turbo path)
- `purpose`: "root" (data), "DB" (models), "metrics" (results), "hyperparams"
- `stage`: "inr", "classifier", "baseline"
- `visualizer`: True (→ sample_visualizer/) or False (→ assets folders)

## Visualizer Mode

**Critical for preventing data loss:**

When training experiments in progress:
1. Enable `visualizer = True` in INR.py and train_encoder+classifier.py
2. Results go to `sample_visualizer/{INR,classifier}/` (isolated, can be safely deleted)
3. When experiment complete, results can be moved to proper `*_res_assets/` folders
4. **WARNING**: Running without visualizer mode OVERWRITES previous results

Both INR and classifier must use visualizer mode together for consistency. However, a dedicated visualizer mode is not yet set up for classifier. User is manually moving data back and forth into `*_res_assets/` from INR visualizer.


## Device Configuration

Set at top of all main scripts:
```python
import utils_local

device = 'cuda'  # Options: 'cuda', 'mps' (Apple), 'cpu'
deviceUnavailFail = False  # True = exit if device unavailable; False = fallback to CPU
device = utils_local.setDevice(device, deviceUnavailFail, verbose=True)
```

Device auto-detection happens at import time. GPU is **strongly recommended** for:
- High-res INR fitting (30+ mins on CPU for single 2K×2K image)
- Classifier training (recommended but not required)

## Core Data Structure: DatasetDB

Located in `pyscripts/dataset_generator.py`. This is the backbone linking images to their INRs:

```python
from dataset_generator import DatasetDB

db = DatasetDB(masterPath="path/to/INR_storage", datasetType="low", 
               numClasses=6, classNames=["AMD", "DR", "Glaucoma", "Cataracts", "Myopia", "Normal"])

# Database contains:
# - trainArr, testArr, valArr: Lists of tuples (inr_key, filepath, label, fitted)
# - Metadata: numTrain, testFitted, valFitted, classNames, etc.
```

**Filesystem enforcement:**
```
INR_storage/
├── low_res_data/{train,test,val}/{class}/{image.png}
├── high_res_data/{train,test,val}/{class}/{image.png}
├── low_res_INR_db/
│   ├── train_INR_models/ (.pth files)
│   ├── test_INR_models/
│   ├── train_INR_rec/ (reconstructed images)
│   └── trainArrSave.pkl (dataset DB)
└── high_res_INR_db/ (similar structure)
```

## INR Architecture Modules

Located in `pyscripts/modules/`:
- **SIREN** (siren.py): Default; uses sin activations with frequency modulation (omega0)
- **WIRE** (wire.py): Hybrid sin/ReLU with wire loss
- **Gauss** (gauss.py): Gaussian activations
- Others: relu.py, mfn.py, motion.py, lin_inverse.py

Configuration at top of INR.py:
```python
nonLinearity = 'siren'  # Change to 'wire', 'relu', etc.
firstOmega0 = 40        # Frequency of sinusoid
hiddenOmega0 = 40
sigma0 = 30             # Gaussian width (for Gauss nonlinearity)
hiddenLayers = 4
hiddenFeatures = 128
```

**Important**: Only instantiate MLPs per pattern in INR.py. Do NOT modify modules directly.

## Learning Rate Schedule

Custom learning rate function for per-image optimization in INR.py:
```python
pixelsPerEpoch = 2578987  # High-res; adjust for low-res
maxEpochs = 100
```

The learning rate adapts based on image resolution to prevent underfitting on high-res images. This is **not static** per image.

## Hyperparameter Optimization

Run via `INR_grid_search_laplacian.py`:
```bash
python INR_grid_search_laplacian.py
```

Optimizes for weighted SSIM + PSNR on low-res images. Results stored in `{dataset}_res_assets/hyperparameter_optim_assets/`.

## Model Architecture Patterns

See `pyscripts/model_architectures.py`:
- **Encoder** (Conv1D-based): Compresses INR weights to latent embedding
- **PSWE**: Pooling-based Sliced-Wasserstein encoder (alternative)
- **DeepSetEncoder**: Multi-branch attention-based encoder
- **FCClassifier**: Dense layers for final classification
- **ProbeClassifier**: Simpler probe for debugging

All classifiers inherit from nn.Module and expect embeddings of fixed dimensionality.

## Conventions & Patterns

1. **Global config at script top**: No config files; edit variables directly in INR.py, train_encoder+classifier.py
2. **Console output for debugging**: Use print() with clear prefixes (no logging framework)
3. **Pickle for serialization**: Database and metadata stored as .pkl files
4. **PNG reconstructions**: INR reconstructions always saved as 8-bit PNG
5. **Matplotlib headless mode**: `matplotlib.use("Agg")` for HPC clusters without GUI
6. **Metrics as dicts/arrays**: Loss curves, confusion matrices, PSNR/SSIM saved as .txt or .png
7. **Early stopping**: Standard practice; configured in train_encoder+classifier.py (minEpochs, epsilon window)

## Integration Points

- **torch for all ML**: PyTorch 2.10.0; no TensorFlow in main pipeline
- **torchvision**: Data augmentation (v2), pre-trained models
- **timm**: Transformer-based models (RetFound import in classifier)
- **scikit-metrics**: No explicit import; metrics computed manually
- **matplotlib/seaborn**: Plots and confusion matrices only
- **SLURM/HPC**: Job arrays for parallel INR fitting on clusters

## Debugging & Common Patterns

- **Check weight layer names**: `pyscripts/DEBUGGING/check_weight_layer_names.py`
- **Sharpness analysis**: `sharpness_analysis.py` compares INR vs original clarity
- **Loss variation with seed**: `lossVariationwithSeedChange` experiment
- **Sample visualizer**: Always use before overwriting main assets
- **Error logs**: Stored in terminal .log/.err files under shellscripts/

## Project Structure Rules

- **INR_main/**: All code; no data
- **INR_storage/**: All datasets, models, reconstructions; avoid symlinks for HPC compatibility
- **pyscripts/**: Single entry points; no sub-packages for utilities
- **.gitattributes**: Tracks binary files (.pth, .pkl, images) via Git LFS

