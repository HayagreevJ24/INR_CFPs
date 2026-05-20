## Sanity Check 1
***
**Purpose:** Use the baseli |  n | e s to isolate the flaw in the architecture. 
<br> If the flaw is in the INRs missing vascular micro-anomalies in DR, baseline should predict normal for INR reconstructed DR images.
Otherwise, the problem is with the classifier.

**Evidence**:
- **9** (high resolution, test set, DR) images with varying level of severity
- Corresponding reconstructions of those DR images
- INR predictions (trainMetrics.txt)

**Results**:
- 60% (6 out of 10) images misclassified as either normal or cataract were correctly classified by the baseline as DR.
- INR image 1138 is low grade DR; correctly identified as DR by encoder + classifier but misclassified by baseline as normal. Not unusual, given that the encoder + classifier is making wrong predictions with high confidence, it has outputted a random, high-confidence prediction for mild DR as DR.
- 1598, 1190 are concerning and evidence wrong labeling: 1190 is predicted as AMD on both original and INR rec, but is labeled as DR. Visually, it looks to be a DR image with exudates, cotton wool spots, and aneurysms. 1590 is the other eye of the same patient and is correctly predicted as DR by baseline. 
  - Could it be that this is a genuine misclassification by the baseline?
- 2025 was predicted as AMD by the baseline classifier. Visually, it resembles stage II non-proliferative DR (exudates, balloon spots and swelling). Without 3D OCT images, it is difficult to differentiate between exudates and dry-AMD drusen, so it makes sense that the baseline predicted AMD. 

**Conclusion**: The majority results of paired test are in the favor of the classifier flaw hypothesis, but 60% is low enough to mandate label screening. 
Next step: Train the baseline on the **whole** training set with weighted cross entropy (Ahmad). 
***
**Supplement: Table of results**: <br>

| Test INR Key | INR Reconstruction                                  | Characterization                                                                                                 | GT | INR pred | Baseline pred on INR Rec | Baseline pred on source image | 
|:-------------|:----------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------|:-------------|:---------|:------------------------------|:------------------------------|
| 2025         | ![2025_reconstruction.png](2025_reconstruction.png) | Stage II NPR <br> Exudates                                                                                       | DR | Normal   | AMD |  DR | 
| 1565         | ![1565_reconstruction.png](1565_reconstruction.png) | Stage III, possibly PR <br> Severe subretinal bleeding, some hard exudates seen                                  | DR | Normal | **DR** | DR
| 111          | ![111_reconstruction.png](111_reconstruction.png)   | Stage I, essentialy healthy <br> Subtle micro-aneurysms. Right eye of same patient was predicted as DR.          | DR | Normal | **DR** | DR | 
| 1138         | ![1138_reconstruction.png](1138_reconstruction.png) | Stage I NPR <br> Anomalies on right side of field. Prediction pattern - INRs are being distorted?                | DR | DR | Normal | DR
| 1190, 1598   |  ![1190_reconstruction.png](1190_reconstruction.png)![1598_reconstruction.png](1598_reconstruction.png) | Stage II NPR <br> Exudates, balloon clots. This is a tricky once - the exudates in the left eye look like drusen | Cataract <br> AMD | DR <br> AMD | **DR** <br> AMD | DR <br> AMD |
| 1479 | ![1479_reconstruction.png](1479_reconstruction.png) | Stage III PR <br> Severe hemmorhaging, exudates, neovascularization | DR | DR | **DR** | DR | 
| 930 | ![930_reconstruction.png](930_reconstruction.png) | Stage II (PR?) <br> Retinal pigmentation loss, microaneurysms| DR | Normal | **DR** | DR | 
| 731 | ![731_reconstruction.png](731_reconstruction.png) | Stage I <br> Some hard exudates in the bottom right | DR | Normal | **DR** | DR 