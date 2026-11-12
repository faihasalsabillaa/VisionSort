# P2 – Waste Material Classification

This component classifies detected waste objects into material categories using a ResNet-18 image classifier.

## Method
- Dataset: TACO (Trash Annotations in Context)
- Object crops extracted from TACO annotations
- Six classification classes:
  - Plastic
  - Paper
  - Metal
  - Glass
  - Styrofoam
  - Contaminated waste
- Model: Pretrained ResNet-18
- Training: Classifier-head training followed by fine-tuning of layer4
- Evaluation: Validation macro-F1, test accuracy, macro-F1, and classification report

## Notebook
`waste classification_P2_ResNet18.ipynb`

The notebook contains the dataset preparation, training, evaluation, and initial end-to-end YOLO26 + ResNet-18 demonstration.

## Requirements
- Google Colab
- GPU recommended
- Google Drive access to P1's shared files
- TACO dataset
