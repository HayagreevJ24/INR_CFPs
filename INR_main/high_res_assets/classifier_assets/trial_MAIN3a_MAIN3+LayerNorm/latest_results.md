# Changes made to loss

- Step 1: Corrected division by batch size causing gradient squashing, now dividing by sum of weights. 
- Step 2: Implemented trivial affine gamma scheduling
Continue with learning rate and steps described in the notebook. 
- Remember to correct the core issue first, and then fine tune. You are fine-tuning too early.
