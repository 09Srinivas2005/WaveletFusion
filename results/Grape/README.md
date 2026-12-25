# Grape Disease

4 classes. Values are as reported in the paper.

| Run | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| Main split (76/24) | 99.76 | 99.77 | 99.77 | 99.77 | 99.85 | 0.0083 |
| Fold 1 | 99.86 | 99.86 | 99.86 | 99.86 | 99.86 | 0.0042 |
| Fold 2 | 99.82 | 99.82 | 99.82 | 99.82 | 99.82 | 0.0035 |
| Fold 3 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.0007 |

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

<img src="explainability/inputs/1Original_Grape___healthy.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Grape___Black_rot.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Grape___Leaf_blight_%28Isariopsis_Leaf_Spot%29.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Grape___healthy.jpg" alt="example" width="200">

**Grad-CAM**

<img src="explainability/gradcam/Main_split/1GradCam_%27Grape___healthy%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Grape___Black_rot%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Grape___Leaf_blight_%28Isariopsis_Leaf_Spot%29%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Grape___healthy%27.jpg" alt="example" width="200">

**LIME**

<img src="explainability/lime/Main_split/1Lime_Grape___healthy.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Grape___Black_rot.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Grape___Leaf_blight_%28Isariopsis_Leaf_Spot%29.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Grape___healthy.jpg" alt="example" width="200">

**Score-CAM (supplementary)**

<img src="explainability/scorecam/Main_split/1scorecam_overlay_Original_Grape___healthy.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Grape___Black_rot.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Grape___Leaf_blight_%28Isariopsis_Leaf_Spot%29.jpg" alt="example" width="200"> <img src="explainability/scorecam/Main_split/scorecam_overlay_Original_Grape___healthy.jpg" alt="example" width="200">

All images are in [explainability](explainability).
