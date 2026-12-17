# Liver MRI segmentation with few labels: in-browser demo

A 2D U-Net that segments the liver on abdominal T2 MRI, trained mostly on CT plus only 30 labelled MRI patients and
diffusion-generated synthetic MRI. This Space is a static page: the fp32 ONNX model runs **in your browser** with
ONNX Runtime Web, with the same preprocessing, test-time-augmentation uncertainty and quality checks as the Python
package. Images are never uploaded.

On 34 AMOS22 patients from unseen hospitals: **0.913** per-patient Dice (baseline 0.827).

Full project, 3D volumetry, API and model card: https://github.com/mRqube/liver-mri-segmentation

> ⚠️ Research demo. Not a medical device; not for diagnosis or treatment.

Code MIT · model weights CC BY-NC-SA 4.0 (non-commercial) · example images AMOS22, CC BY 4.0.
