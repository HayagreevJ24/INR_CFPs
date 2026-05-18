# Debugging step 1 for overfitting on low resolution dataset: Confirm that the weights are being imported correctly from Reyansh's model.
import torch 
import os
reyansh_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "reyansh_assets", "model_epoch_221.pth")
    )

state_dict = torch.load(reyansh_path, map_location=torch.device('cpu'))
print(f"REYANSH LAYER NAMES: \n ENCODER: f{state_dict.get('encoder_state_dict').keys()}\nCLASSIFIER: f{state_dict.get('classifier_state_dict').keys()}")


my_path_classifier =  os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "classifier_assets", "classifier.pth")
    )
my_path_encoder = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "classifier_assets", "encoder.pth")
    )
my_encoder = torch.load(my_path_encoder, map_location=torch.device('cpu'))
my_classifier = torch.load(my_path_classifier, map_location=torch.device('cpu'))

print(f"\nMY LAYER NAMES: ENCODER: {my_encoder.keys()} \n CLASSFIER: f{my_classifier.keys()}")
