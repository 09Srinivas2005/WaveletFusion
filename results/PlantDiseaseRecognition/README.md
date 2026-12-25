# Plant Disease Recognition

3 classes. Values are as reported in the paper.

| Run | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| Main split (76/24) | 98.79 | 98.80 | 98.80 | 98.80 | 99.10 | 0.0489 |
| Fold 1 | 98.49 | 98.55 | 98.49 | 98.50 | 98.81 | 0.0645 |
| Fold 2 | 98.19 | 98.21 | 98.19 | 98.19 | 98.61 | 0.0613 |
| Fold 3 | 98.19 | 98.23 | 98.19 | 98.19 | 98.61 | 0.0655 |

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

<img src="explainability/inputs/2Original_Healthy.jpg" alt="example" width="200"> <img src="explainability/inputs/2Original_Rust.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Powdery.jpg" alt="example" width="200">

**Grad-CAM**

<img src="explainability/gradcam/Main_split/2GradCam_%27Healthy%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/2GradCam_%27Rust%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Powdery%27.jpg" alt="example" width="200">

**LIME**

<img src="explainability/lime/Main_split/2Lime_Healthy.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/2Lime_Rust.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Powdery.jpg" alt="example" width="200">

**Score-CAM (supplementary)**

<img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Healthy.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Powdery.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Rust.jpg" alt="example" width="200">

All images are in [explainability](explainability).
