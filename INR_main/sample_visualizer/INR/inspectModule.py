import torch
import matplotlib.pyplot as plt
import numpy as np
import torchvision.io
from PIL import Image

def genCoordinates(W, H) -> torch.Tensor:
    xCo = torch.linspace(-1, 1, W)
    yCo = torch.linspace(-1, 1, H)
    X, Y = torch.meshgrid(xCo, yCo, indexing='xy')
    coordinates = torch.hstack((X.reshape(-1, 1), Y.reshape(-1, 1)))[None, ...]
    return coordinates



INRWeights = torch.load("/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/test_INR_models/5141_model.pth", map_location="cpu")
print(INRWeights.keys())



import torch
import torchvision


def getHeatMap(mus, gammas, fpath, chunk_size=100000):
    # Heatmap of neuronal contributions superimposed onto reconstruction fpath
    """
    mus: tensor of shape (L, 2, d)
    gammas: tensor of shape (L, 2, d)
    chunk_size: number of pixels to process simultaneously.
    """
    H, W = 3244, 3244

    # 1. Generate base coordinates (1, H*W, 2)
    coords = genCoordinates(W, H).to("cuda")

    # Pre-allocate the final flattened basis tensor
    final_basis = torch.zeros(H * W, device=mus.device)

    # 2. Pre-process parameters to broadcast with the chunk
    # mus_b: (L, 1, 2, d), gammas_sq: (L, 1, 2, d)
    mus_b = mus.unsqueeze(1)
    gammas_sq = (gammas ** 2).unsqueeze(1)

    # 3. Spatial chunking along dim 1 (the H*W dimension)
    for i in range(0, H * W, chunk_size):
        # c_chunk: (1, B, 2, 1) where B is chunk_size
        c_chunk = coords[:, i: i + chunk_size, :].unsqueeze(-1)

        # scaled_dist shape becomes (L, B, 2, d) through broadcasting
        scaled_dist = gammas_sq * ((c_chunk - mus_b) ** 2)

        # Sum over the 2 spatial coordinates (x,y) -> (L, B, d)
        basis_chunk = torch.exp(-scaled_dist.sum(dim=2))

        # Sum across all layers (dim=0), then take max neuron (dim=-1) -> (B,)
        basis_chunk, _ = torch.max(basis_chunk.sum(dim=0), dim=-1)

        # Store in the pre-allocated tensor
        final_basis[i: i + chunk_size] = basis_chunk

    import matplotlib.cm as cm
    import numpy as np

    # 4. Reshape to 2D and ensure it is a float between 0 and 1
    basis_norm = final_basis.reshape(H, W).cpu() / 5.0 # max value of gate summed across all layers is 5.0

    # Apply the 'jet' colormap. cm.jet returns floats in [0, 1] of shape (H, W, 4)
    # We slice [..., :3] to drop the colormap's built-in alpha channel to get pure RGB
    heatmap_rgb = cm.jet(basis_norm)[..., :3]

    # 5. I/O operations
    # Read the image, permute to (H, W, 3), and normalize to [0, 1] floats
    image_rec = torchvision.io.read_image(fpath).permute(1, 2, 0).cpu().numpy() / 255.0

    # Blend the images. Adjust the alpha parameter to control heatmap intensity.
    # alpha = 0.4 means 40% heatmap color, 60% original image detail.
    alpha = 0.6
    blended_image = (1.0 - alpha) * image_rec + alpha * heatmap_rgb

    # Clip just to be safe, then save
    blended_image = np.clip(blended_image, 0, 1)
    plt.imsave("heatmap_overlay.png", blended_image)

weightDict = {}

mus = []
gammas = []

for i in range(5):
    weightDict[f"layer_{i}_mu_x"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.mu'].squeeze(0).squeeze(0).numpy()[0, :]
    mus.append(INRWeights[f'_orig_mod.net.{i}.RBFKernel.mu'].squeeze(0)) # (1, 1, 2, d) -> (1, 2, d)
    weightDict[f"layer_{i}_mu_y"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.mu'].squeeze(0).squeeze(0).numpy()[1, :]
    # weightDict[f"layer_{i}_gamma_x"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.gamma'].squeeze(0).squeeze(0).numpy()[0, :]
    # weightDict[f"layer_{i}_gamma_y"] = INRWeights[f'_orig_mod.net.{i}.RBFKernel.gamma'].squeeze(0).squeeze(0).numpy()[1, :]
    gammas.append(INRWeights[f'_orig_mod.net.{i}.RBFKernel.gamma'].squeeze(0))  # (1, 1, 2, d) -> (1, 2, d)

mus = torch.cat(mus)
print(mus.shape)
gammas = torch.cat(gammas)
print(gammas.shape)
getHeatMap(mus.cuda(), gammas.cuda(), "/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/test_INR_rec/5141_reconstruction.png")




# Pass the dictionary values directly as a list of arrays, and keys as labels
plt.boxplot(list(weightDict.values()), tick_labels=list(weightDict.keys()))

# Rotate labels so they don't overlap on the X-axis
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("mu_boxplot.png")
plt.show()
plt.clf()

# Visualize the localization heatmap for a neuron
# layerNumber = 1  # 0..4
# mu = INRWeights[f'_orig_mod.net.{layerNumber}.RBFKernel.mu'] # (1, 1, 2, d)
# gamma = INRWeights[f'_orig_mod.net.{layerNumber}.RBFKernel.gamma'] # (1, 1, 2, d)
# coords = genCoordinates(5000, 5000) # (1, coords, 2)
# scaledL2 = (gamma ** 2) * ((coords.unsqueeze(-1) - mu) ** 2) # (1, coords, 2, d)
# basis = torch.sum(scaledL2, dim=2, keepdim=False) # (1, coords, d)
# gate = torch.exp(-basis) # (1, coords, d)
#
# import torchvision.io as io
# import torch
# import matplotlib.pyplot as plt
# import numpy as np
#
# # 1. Fix the shape!
# # We need (Frames, Height, Width). We use .view() then .permute()
# # to move the 192 dimension to the very front.
# video_data = gate.view(5000, 5000, 192).permute(2, 0, 1)  # Shape: (192, 5000, 5000)
#
# # 2. Normalize the tensor to [0.0, 1.0] so the colormap maps correctly
# video_data = video_data - video_data.min()
# video_data = video_data / video_data.max()
# video_data_np = video_data.detach().cpu().numpy()
#
# # 3. Pre-allocate the final video tensor
# # Torchvision strictly requires (Frames, Height, Width, Channels) as uint8
# frames, h, w = video_data_np.shape
# video_uint8 = torch.zeros((frames, h, w, 3), dtype=torch.uint8)
#
# cmap = plt.get_cmap('viridis')  # Change to 'magma' or 'jet' if you prefer
#
# print("Applying colormap frame-by-frame to save RAM...")
# for i in range(frames):
#     # Apply colormap to a single 5000x5000 frame
#     rgba_frame = cmap(video_data_np[i])
#
#     # Strip the alpha channel, scale to 255, convert to uint8
#     rgb_frame = (rgba_frame[..., :3] * 255).astype(np.uint8)
#
#     # Store in our pre-allocated tensor
#     video_uint8[i] = torch.from_numpy(rgb_frame)
#
# print(f"Writing layer_{layerNumber}.mp4 to disk...")
# # 4. Save using torchvision (Note: you MUST include the .mp4 extension!)
# io.write_video(f'layer_{layerNumber}.mp4', video_uint8, fps=20)
# print("Saved!")