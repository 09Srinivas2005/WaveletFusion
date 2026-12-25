# PlantVillage

38 classes. Values are as reported in the paper.

| Run | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| Main split (76/24) | 99.19 | 99.21 | 99.19 | 99.19 | 99.29 | 0.0274 |
| Fold 1 | 99.03 | 99.05 | 99.03 | 99.02 | 99.15 | 0.0377 |
| Fold 2 | 99.13 | 99.15 | 99.13 | 99.13 | 99.41 | 0.0280 |
| Fold 3 | 99.13 | 99.14 | 99.13 | 99.13 | 99.48 | 0.0281 |

## Main split

**Training and validation curves**

<img src="main_split/training_curves.png" alt="Training and validation curves" width="420">

**Confusion matrix**

<img src="main_split/confusion_matrix.png" alt="Confusion matrix" width="420">

**t-SNE**

<img src="main_split/tsne.jpg" alt="t-SNE" width="420">

The percentage in a plot title can differ slightly from the table.

## Three-fold runs

<details><summary>Fold 1</summary>

**Curves**

<img src="three_fold/fold_1/training_curves.png" alt="Curves" width="420">

**Confusion matrix**

<img src="three_fold/fold_1/confusion_matrix.png" alt="Confusion matrix" width="420">

**Precision-recall**

<img src="three_fold/fold_1/precision_recall_curve.png" alt="Precision-recall" width="420">

**t-SNE**

<img src="three_fold/fold_1/tsne.jpg" alt="t-SNE" width="420">

</details>

<details><summary>Fold 2</summary>

**Curves**

<img src="three_fold/fold_2/training_curves.png" alt="Curves" width="420">

**Confusion matrix**

<img src="three_fold/fold_2/confusion_matrix.png" alt="Confusion matrix" width="420">

**Precision-recall**

<img src="three_fold/fold_2/precision_recall_curve.png" alt="Precision-recall" width="420">

**t-SNE**

<img src="three_fold/fold_2/tsne.jpg" alt="t-SNE" width="420">

</details>

<details><summary>Fold 3</summary>

**Curves**

<img src="three_fold/fold_3/training_curves.png" alt="Curves" width="420">

**Confusion matrix**

<img src="three_fold/fold_3/confusion_matrix.png" alt="Confusion matrix" width="420">

**Precision-recall**

<img src="three_fold/fold_3/precision_recall_curve.png" alt="Precision-recall" width="420">

**t-SNE**

<img src="three_fold/fold_3/tsne.jpg" alt="t-SNE" width="420">

</details>

## Explainability

**Input images**

<img src="explainability/inputs/Original_Cherry_%28including_sour%29___Powdery_mildew.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Grape___Esca_%28Black_Measles%29.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Pepper%2C_bell___healthy.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Potato___Early_blight.jpg" alt="example" width="200">

**Grad-CAM**

<img src="explainability/gradcam/Main_split/GradCam_%27Cherry_%28including_sour%29___Powdery_mildew%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Grape___Esca_%28Black_Measles%29%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Pepper%2C_bell___healthy%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Potato___Early_blight%27.jpg" alt="example" width="200">

**LIME**

<img src="explainability/lime/Main_split/Lime_Cherry_%28including_sour%29___Powdery_mildew.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Grape___Esca_%28Black_Measles%29.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Pepper%2C_bell___healthy.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Potato___Early_blight.jpg" alt="example" width="200">

**Score-CAM (supplementary)**

<img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Cherry_%28including_sour%29___Powdery_mildew.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Grape___Esca_%28Black_Measles%29.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Pepper%2C_bell___healthy.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Potato___Early_blight.jpg" alt="example" width="200">

All images are in [explainability](explainability).
