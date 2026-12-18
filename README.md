# Face Mask Detection — Data Preparation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Preparing the Kaggle Face Mask Detection dataset for an object-detection model that finds faces in an image and classifies each one into three classes:

| Class | Box colour |
|---|---|
| `with_mask` | green |
| `without_mask` | red |
| `mask_weared_incorrect` | orange |

## Dataset

[Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) by andrewmvd: images with bounding-box annotations in Pascal VOC (XML) format.

## What the notebook does

1. Downloads the dataset with the Kaggle API
2. Parses each XML annotation into a list of objects with a class name and a bounding box `(xmin, ymin, xmax, ymax)`
3. Maps classes to integer labels (0 is reserved for background, as detection models expect)
4. Draws the bounding boxes on the images, coloured by class, to check the annotations

## Next steps

- Train a detector on the parsed annotations (for example Faster R-CNN or a CNN classifier on cropped faces)
- Evaluate with precision, recall and mAP per class

## How to run

Open `Copy of Second task face mask detection.ipynb` in Google Colab. You need a `kaggle.json` API token.

```bash
pip install numpy pandas matplotlib kaggle
```

---

Part of the machine learning internship at SYNC INTERN'S.
**Author:** [Mostafa Mohamed](https://www.linkedin.com/in/mostafa-mohamed-561633276)
