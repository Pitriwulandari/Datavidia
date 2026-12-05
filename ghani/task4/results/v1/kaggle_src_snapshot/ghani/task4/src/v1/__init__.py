"""Task-4 v1 shared constants."""
COMPETITION_CLASSES = (1, 2, 3, 4)          # Alfa, Beta, Gama, Delta
HF_NUM_LABELS = 4                            # zero-indexed 0..3 for HF
CAT_TO_HF = {1: 0, 2: 1, 3: 2, 4: 3}         # competition -> HF id
HF_TO_CAT = {v: k for k, v in CAT_TO_HF.items()}
MODEL_ID = "facebook/mask2former-swin-large-coco-panoptic"
THING_CATS = (2, 3, 4)
STUFF_CATS = (1,)
