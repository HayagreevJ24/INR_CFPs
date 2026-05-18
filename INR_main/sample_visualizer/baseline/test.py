import pickle as pkl
arr = [('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/111_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/731_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/930_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/1138_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/1190_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/1479_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/1565_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/1598_reconstruction.png', [0, 1, 0, 0, 0, 0]), ('/home/hayagjey/Desktop/INR_main/sample_visualizer/baseline/2025_reconstruction.png', [0, 1, 0, 0, 0, 0])]


with open("trainarrSave.pkl", "wb") as f:
    pkl.dump(arr, f)


