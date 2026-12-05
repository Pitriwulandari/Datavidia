"""Task-4 v2 — fast inference engine + 6-bucket corruption benchmark."""

MODEL_ID_COCO = "facebook/mask2former-swin-large-coco-panoptic"
MODEL_ID_ADE = "facebook/mask2former-swin-large-ade-panoptic"
HF_TO_CAT = {0: 1, 1: 2, 2: 3, 3: 4}
CAT_TO_HF = {1: 0, 2: 1, 3: 2, 4: 3}
