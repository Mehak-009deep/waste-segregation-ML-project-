# AI-Based Smart Waste Segregation System (ML + CNN + YOLOv8)

Classifies waste images into 6 classes - cardboard, glass, metal, paper, plastic, trash -
and suggests the correct bin. Three approaches are compared on the **same held-out test set**:

| Approach | Model |
|---|---|
| Classical ML | Hand-crafted features (HSV, RGB, HOG, LBP, edges = 1375 values) + RF / KNN / LogReg / SVM |
| Deep learning | CNN - MobileNetV2 transfer learning (or a plain CNN with `--backbone scratch`) |
| YOLO | YOLOv8n-cls (Ultralytics classification) |

## Setup
```bash
python -m venv venv && venv\Scripts\activate      # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```
Put the dataset (e.g. Kaggle "Garbage Classification" / TrashNet) as `dataset/<class>/*.jpg`.

## Run order
```bash
python 01_analyze_dataset.py     # audit: counts, imbalance, corrupt files, duplicates
python 02_prepare_split.py       # ONE 70/15/15 stratified split for every model (dedupes first)
python 03_extract_features.py    # features for classical ML
python 04_train_ml.py            # fit on train, pick on val, report on test
python 05_train_cnn.py           # add --backbone scratch for a plain CNN
python 06_train_yolo.py          # YOLOv8 classification
python 07_compare_models.py      # table + charts from the real saved metrics
python 08_predict.py --model yolo --image path/to/image.jpg
python 09_live_demo.py           # webcam demo (SPACE = count, Q = quit)
```
Outputs: `models/` (weights), `results/` (metrics JSON, confusion matrices, charts).

## Method (what makes the comparison fair)
* One split, created once, shared by all models; exact duplicate images removed before splitting.
* Models are fit on **train**, tuned/selected on **val**, and evaluated on **test exactly once**.
* Because classes are imbalanced, **macro-F1** and per-class recall are reported next to accuracy.
* Class weights are used for ML and CNN training.

## Results
Run step 7 and paste your own table here (do not copy numbers from other runs):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| ... | ... | ... |

## Limitations / future work
* Dataset images are mostly single objects on a plain background; real-world bins (clutter,
  lighting, occlusion) will score lower. Test with your own photos.
* A classifier assumes one item per image. For multiple items use object detection
  (YOLOv8 detect) with a bounding-box dataset.
* The "trash" class is small and visually diverse - check its recall in the confusion matrix.
* Idea: add Grad-CAM, ONNX/TFLite export, and a small Streamlit/Gradio web app.

## Team Members

| Photo | Name | Role |
|---|---|---|
| <img src="https://github.com/Mehak-009deep.png" width="60"> | [Mehakdeep Kaur](https://github.com/Mehak-009deep) | Coder, model tester, PPT maker, Report handler |
| <img src="https://github.com/e54trr5e.png" width="60"> | [Krrish](https://github.com/e54trr5e) | Coder, model trainer |
