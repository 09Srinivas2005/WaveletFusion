# New Plant Diseases

38 classes. Values are as reported in the paper.

| Run | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| Main split (76/24) | 99.15 | 99.18 | 99.16 | 99.15 | 99.56 | 0.0256 |
| Fold 1 | 99.09 | 99.11 | 99.09 | 99.09 | 99.51 | 0.0335 |
| Fold 2 | 99.14 | 99.16 | 99.14 | 99.14 | 99.56 | 0.0276 |
| Fold 3 | 99.44 | 99.44 | 99.44 | 99.43 | 99.70 | 0.0201 |

## Main split

**Training and validation curves**

<img src="main_split/training_curves.png" alt="Training and validation curves" width="420">

**Confusion matrix**

<img src="main_split/confusion_matrix.png" alt="Confusion matrix" width="420">

**t-SNE**

<img src="main_split/tsne.png" alt="t-SNE" width="420">

The percentage in a plot title can differ slightly from the table.

## Three-fold runs

Figures for three-fold runs are not included for this dataset.

## Explainability

**Input images**

<img src="explainability/inputs/Original_Corn_%28maize%29___Cercospora_leaf_spot%20Gray_leaf_spot.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Corn_%28maize%29___Common_rust_.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Grape___Esca_%28Black_Measles%29.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Pepper%2C_bell___healthy.jpg" alt="example" width="200">

**Grad-CAM**

<img src="explainability/gradcam/Main_split/GradCam_%27Corn_%28maize%29___Cercospora_leaf_spot%20Gray_leaf_spot%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Corn_%28maize%29___Common_rust_%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Grape___Esca_%28Black_Measles%29%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Pepper%2C_bell___healthy%27.jpg" alt="example" width="200">

**LIME**

<img src="explainability/lime/Main_split/Lime_Corn_%28maize%29___Cercospora_leaf_spot%20Gray_leaf_spot.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Corn_%28maize%29___Common_rust_.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Grape___Esca_%28Black_Measles%29.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Pepper%2C_bell___healthy.jpg" alt="example" width="200">

**Score-CAM (supplementary)**

<img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Corn_%28maize%29___Cercospora_leaf_spot%20Gray_leaf_spot.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Corn_%28maize%29___Common_rust_.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Grape___Esca_%28Black_Measles%29.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Pepper%2C_bell___healthy.jpg" alt="example" width="200">

All images are in [explainability](explainability).
