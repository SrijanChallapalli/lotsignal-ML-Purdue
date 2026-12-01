# Weights

The .pth files are too big for git. Download them from Richard's Drive links (shared in #object-detection on Nov 27) and drop them here with these exact names:

| File | What it is |
|---|---|
| `OverviewDetection.pth` | ResNet50 fine-tuned on UC Merced (higher accuracy, use for the MVP demo) |
| `OverviewDetectionFromScratch.pth` | Small 2-conv CNN trained from scratch on UC Merced (lower accuracy) |

- Finetuned: https://drive.google.com/file/d/1Y5oA1wrkI24Jn7JROTTGR-SaRPMhL_9P/view
- From scratch: https://drive.google.com/file/d/14a2WpvtSJ5Mzczx9Sv3Jjtu5rlXiKSOL/view

The app skips any model whose file is missing, so one file is enough to run it.
