# Example images

The six slices and their liver masks come from **AMOS22**: Ji et al., *AMOS: A Large-Scale
Abdominal Multi-Organ Benchmark for Versatile Medical Image Segmentation*, NeurIPS 2022
(https://zenodo.org/records/7262581), licensed **CC BY 4.0**.

Changes: the MRI volumes were reoriented to radiological view, single axial slices were extracted,
min-max scaled to 8-bit PNG, and the liver label (6) was kept as a binary mask (`*_gt.png`).
None of these patients were used to train the models.
