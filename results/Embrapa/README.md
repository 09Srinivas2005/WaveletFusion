# Embrapa

93 classes. Values are as reported in the paper.

| Run | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| Main split (76/24) | 90.85 | 91.22 | 90.85 | 90.79 | 91.76 | 0.3023 |
| Fold 1 | 94.64 | 95.03 | 94.64 | 94.53 | 94.52 | 0.1726 |
| Fold 2 | 90.94 | 91.33 | 90.93 | 90.66 | 90.93 | 0.3459 |
| Fold 3 | 91.14 | 91.67 | 91.14 | 91.12 | 91.92 | 0.3104 |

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

<img src="explainability/inputs/Original_Caf%C3%A9%20%28Coffee%29%20-%20Ferrugem%20%28Rust%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Caf%C3%A9%20%28Coffee%29%20-%20Phoma%20%28Brown%20leaf%20spot%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Citros%20%28Citrus%29%20-%20Alga%20%28Algae%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Coqueiro%20%28Coconut%20Tree%29%20-%20Lixa%20Pequena%20%28Lixa%20pequena%29%20-%20Cropped.jpg" alt="example" width="200">

**Grad-CAM**

<img src="explainability/gradcam/Main_split/GradCam_%27Caf%C3%A9%20%28Coffee%29%20-%20Ferrugem%20%28Rust%29%20-%20Cropped%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Caf%C3%A9%20%28Coffee%29%20-%20Phoma%20%28Brown%20leaf%20spot%29%20-%20Cropped%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Citros%20%28Citrus%29%20-%20Alga%20%28Algae%29%20-%20Cropped%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Coqueiro%20%28Coconut%20Tree%29%20-%20Lixa%20Pequena%20%28Lixa%20pequena%29%20-%20Cropped%27.jpg" alt="example" width="200">

**LIME**

<img src="explainability/lime/Main_split/Lime_Caf%C3%A9%20%28Coffee%29%20-%20Ferrugem%20%28Rust%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Caf%C3%A9%20%28Coffee%29%20-%20Phoma%20%28Brown%20leaf%20spot%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Citros%20%28Citrus%29%20-%20Alga%20%28Algae%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Coqueiro%20%28Coconut%20Tree%29%20-%20Lixa%20Pequena%20%28Lixa%20pequena%29%20-%20Cropped.jpg" alt="example" width="200">

**Score-CAM (supplementary)**

<img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Caf%C3%A9%20%28Coffee%29%20-%20Ferrugem%20%28Rust%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Caf%C3%A9%20%28Coffee%29%20-%20Phoma%20%28Brown%20leaf%20spot%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Citros%20%28Citrus%29%20-%20Alga%20%28Algae%29%20-%20Cropped.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Coqueiro%20%28Coconut%20Tree%29%20-%20Lixa%20Pequena%20%28Lixa%20pequena%29%20-%20Cropped.jpg" alt="example" width="200">

All images are in [explainability](explainability).
