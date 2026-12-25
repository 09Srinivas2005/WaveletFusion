# Results

Values are as reported in the paper. The same numbers are in [all_results.csv](all_results.csv).

## Main split (76/24)

| Dataset | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| [PlantVillage](PlantVillage/README.md) | 99.19 | 99.21 | 99.19 | 99.19 | 99.29 | 0.0274 |
| [New Plant Diseases](NewPlantDiseases/README.md) | 99.15 | 99.18 | 99.16 | 99.15 | 99.56 | 0.0256 |
| [Embrapa](Embrapa/README.md) | 90.85 | 91.22 | 90.85 | 90.79 | 91.76 | 0.3023 |
| [Plant Disease Recognition](PlantDiseaseRecognition/README.md) | 98.79 | 98.80 | 98.80 | 98.80 | 99.10 | 0.0489 |
| [Grape Disease](Grape/README.md) | 99.76 | 99.77 | 99.77 | 99.77 | 99.85 | 0.0083 |
| [Augmented Grapevine](GrapeAugumented/README.md) | 99.93 | 99.93 | 99.93 | 99.93 | 99.95 | 0.0032 |
| [Tomato Leaf Disease](Tomato/README.md) | 98.44 | 98.47 | 98.45 | 98.45 | 99.13 | 0.0497 |

## Three-fold runs

| Dataset | Fold | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|---|
| PlantVillage | 1 | 99.03 | 99.05 | 99.03 | 99.02 | 99.15 | 0.0377 |
| PlantVillage | 2 | 99.13 | 99.15 | 99.13 | 99.13 | 99.41 | 0.0280 |
| PlantVillage | 3 | 99.13 | 99.14 | 99.13 | 99.13 | 99.48 | 0.0281 |
| New Plant Diseases | 1 | 99.09 | 99.11 | 99.09 | 99.09 | 99.51 | 0.0335 |
| New Plant Diseases | 2 | 99.14 | 99.16 | 99.14 | 99.14 | 99.56 | 0.0276 |
| New Plant Diseases | 3 | 99.44 | 99.44 | 99.44 | 99.43 | 99.70 | 0.0201 |
| Embrapa | 1 | 94.64 | 95.03 | 94.64 | 94.53 | 94.52 | 0.1726 |
| Embrapa | 2 | 90.94 | 91.33 | 90.93 | 90.66 | 90.93 | 0.3459 |
| Embrapa | 3 | 91.14 | 91.67 | 91.14 | 91.12 | 91.92 | 0.3104 |
| Plant Disease Recognition | 1 | 98.49 | 98.55 | 98.49 | 98.50 | 98.81 | 0.0645 |
| Plant Disease Recognition | 2 | 98.19 | 98.21 | 98.19 | 98.19 | 98.61 | 0.0613 |
| Plant Disease Recognition | 3 | 98.19 | 98.23 | 98.19 | 98.19 | 98.61 | 0.0655 |
| Grape Disease | 1 | 99.86 | 99.86 | 99.86 | 99.86 | 99.86 | 0.0042 |
| Grape Disease | 2 | 99.82 | 99.82 | 99.82 | 99.82 | 99.82 | 0.0035 |
| Grape Disease | 3 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.0007 |
| Augmented Grapevine | 1 | 99.55 | 99.56 | 99.55 | 99.55 | 99.69 | 0.0136 |
| Augmented Grapevine | 2 | 99.76 | 99.76 | 99.76 | 99.76 | 99.84 | 0.1170 |
| Augmented Grapevine | 3 | 99.65 | 99.65 | 99.65 | 99.65 | 99.77 | 0.0131 |
| Tomato Leaf Disease | 1 | 97.35 | 97.45 | 97.35 | 97.35 | 98.49 | 0.0870 |
| Tomato Leaf Disease | 2 | 98.52 | 98.55 | 98.52 | 98.53 | 99.18 | 0.0411 |
| Tomato Leaf Disease | 3 | 97.12 | 97.33 | 97.12 | 97.12 | 98.45 | 0.0549 |

## Cross-dataset validation

| Train -> test | Accuracy | Precision | Recall | F1 | AUC | Loss |
|---|---|---|---|---|---|---|
| [New Plant Diseases -> PlantVillage](cross_dataset/newplant_to_plantvillage/README.md) | 99.05 | 99.08 | 99.05 | 99.05 | 99.43 | - |
| [PlantVillage -> New Plant Diseases](cross_dataset/plantvillage_to_newplant/README.md) | 89.17 | 91.23 | 89.17 | 88.91 | 94.34 | - |
