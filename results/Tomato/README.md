# Tomato Leaf Disease

10 classes. Values are as reported in the paper.

| Run | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| Main split (76/24) | 98.44 | 98.47 | 98.45 | 98.45 | 99.13 | 0.0497 |
| Fold 1 | 97.35 | 97.45 | 97.35 | 97.35 | 98.49 | 0.0870 |
| Fold 2 | 98.52 | 98.55 | 98.52 | 98.53 | 99.18 | 0.0411 |
| Fold 3 | 97.12 | 97.33 | 97.12 | 97.12 | 98.45 | 0.0549 |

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

<img src="explainability/inputs/Original_Tomato___Leaf_Mold.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Tomato___Septoria_leaf_spot.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Tomato___Spider_mites%20Two-spotted_spider_mite.jpg" alt="example" width="200"> <img src="explainability/inputs/Original_Tomato___Tomato_Yellow_Leaf_Curl_Virus.jpg" alt="example" width="200">

**Grad-CAM**

<img src="explainability/gradcam/Main_split/GradCam_%27Tomato___Leaf_Mold%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Tomato___Septoria_leaf_spot%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Tomato___Spider_mites%20Two-spotted_spider_mite%27.jpg" alt="example" width="200"> <img src="explainability/gradcam/Main_split/GradCam_%27Tomato___Tomato_Yellow_Leaf_Curl_Virus%27.jpg" alt="example" width="200">

**LIME**

<img src="explainability/lime/Main_split/Lime_Tomato___Leaf_Mold.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Tomato___Septoria_leaf_spot.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Tomato___Spider_mites%20Two-spotted_spider_mite.jpg" alt="example" width="200"> <img src="explainability/lime/Main_split/Lime_Tomato___Tomato_Yellow_Leaf_Curl_Virus.jpg" alt="example" width="200">

**Score-CAM (supplementary)**

<img src="explainability/scorecam/Fold_1/Fold_1_scorecam_overlay_Original_Tomato___Leaf_Mold.jpg" alt="example" width="200"> <img src="explainability/scorecam/Fold_1/Fold_1_scorecam_overlay_Original_Tomato___Septoria_leaf_spot.jpg" alt="example" width="200"> <img src="explainability/scorecam/Fold_1/Fold_1_scorecam_overlay_Original_Tomato___Spider_mites%20Two-spotted_spider_mite.jpg" alt="example" width="200"> <img src="explainability/scorecam/Fold_1/Fold_1_scorecam_overlay_Original_Tomato___Tomato_Yellow_Leaf_Curl_Virus.jpg" alt="example" width="200">

All images are in [explainability](explainability).
