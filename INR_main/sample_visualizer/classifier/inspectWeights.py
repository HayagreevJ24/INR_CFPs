import torch

fPath = "/home/hayagjey/Desktop/INR_CFPs/INR_storage/high_res_INR_db/test_INR_models/1_model.pth"

weightDict = torch.load(fPath, map_location="cpu")

print(weightDict.keys())

for i in range(5):
    print(f"Layer {i}")
    print("Sine weight norm: ", torch.linalg.norm(weightDict[f'_orig_mod.net.{i}.sineLayer.linear.weight'], ord='fro'))
    print("Gauss weight norm: ", torch.linalg.norm(weightDict[f'_orig_mod.net.{i}.gaussLayer.linear.weight'], ord='fro'))
    print("Sine bias norm: ", torch.linalg.norm(weightDict[f'_orig_mod.net.{i}.sineLayer.linear.bias'], ord=2))
    print("Gauss bias norm: ", torch.linalg.norm(weightDict[f'_orig_mod.net.{i}.gaussLayer.linear.bias'], ord=2))
