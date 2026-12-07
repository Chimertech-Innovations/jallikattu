# DINOv2-Small Cattle Breed Classifier

## Model Details
- Backbone: facebook/dinov2-small
- Input size: 224 x 224
- Input format: RGB
- Feature dimension: 384
- Feature extraction: CLS token
- Feature normalization: L2
- Classifier: StandardScaler + Linear SVC
- Precision: FP32
- Inference runtime: ONNX Runtime
- Execution provider: CPUExecutionProvider

## Class Mapping
0: Other
1: Bargur
2: Kangayam
3: Pulikulam
4: Umblachery

## Model Files
models/dinov2_encoder.onnx
models/breed_classifier.onnx

## Preprocessing
Use the facebook/dinov2-small AutoImageProcessor
configuration. Refer to config/preprocessing_config.json.

The classifier receives the 384-dimensional normalized
CLS-token embeddings from the encoder.

## Validation
The FP32 ONNX pipeline achieved:
- 47 test images
- 100% prediction agreement with the original
  PyTorch + joblib pipeline
- 78.72% test accuracy

See validation/real_image_validation.json.

Note: Prediction agreement is not the same as
classification accuracy.

## Inference
Run the encoder first, then pass its embeddings
to the classifier. Both models are required.
