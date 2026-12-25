# Augmented Grapevine

4 classes. Values are as reported in the paper.

| Run | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| Main split (76/24) | 99.93 | 99.93 | 99.93 | 99.93 | 99.95 | 0.0032 |
| Fold 1 | 99.55 | 99.56 | 99.55 | 99.55 | 99.69 | 0.0136 |
| Fold 2 | 99.76 | 99.76 | 99.76 | 99.76 | 99.84 | 0.1170 |
| Fold 3 | 99.65 | 99.65 | 99.65 | 99.65 | 99.77 | 0.0131 |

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

<img src="explainability/inputs/2Original_Black%20Rot.jpg" alt="example" width="200"> <img src="explainability/inputs/2Original_Healthy.jpg" alt="example" width="200"> <img src="explainability/inputs/2Original_Leaf%20Blight.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_ESCA.jpg" alt="example" width="200">

**Grad-CAM**

<img src="explainability/gradcam/Main_split/2GradCam_%27Black%20Rot%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/2GradCam_%27Healthy%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/2GradCam_%27Leaf%20Blight%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27ESCA%27.jpg" alt="example" width="200">

**LIME**

<img src="explainability/lime/Main_split/2Lime_Black%20Rot.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/2Lime_Healthy.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/2Lime_Leaf%20Blight.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_ESCA.jpg" alt="example" width="200">

**Score-CAM (supplementary)**

<img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Black%20Rot.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_ESCA.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Healthy.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Leaf%20Blight.jpg" alt="example" width="200">

All images are in [explainability](explainability).
