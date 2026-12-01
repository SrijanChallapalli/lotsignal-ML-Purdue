# LotSignal – ML@Purdue

Land-use classifier for overhead/aerial imagery. You upload an image and the model predicts one of the 21 [UC Merced Land Use](https://www.kaggle.com/datasets/abdulhasibuddin/uc-merced-land-use-dataset) classes (parking lot, freeway, dense residential, …) with top-3 confidences.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the .pth files in weights/ (see weights/README.md)
python app.py            # opens http://127.0.0.1:7860
python app.py --share    # temporary public link for demos
```

Command line:

```bash
python predict.py some_image.tif --model "Small CNN from scratch"
```

## How it works

- `landuse/model.py` loads a checkpoint however it was saved: a full model, a bare `state_dict`, a dict wrapping one (`model_state_dict`, `state_dict`, …), or DataParallel weights (`module.` prefix).
- For state_dicts, it reads the architecture straight from the weights:
  - **Finetuned model:** ResNet50 with a Dropout + Linear(2048→21) head. Any torchvision ResNet depth (18/34/50/101/152) is detected.
  - **From-scratch model:** a small CNN (conv 3→6→16, 5×5 kernels, max-pool, then 3 linear layers). Its image size (224px) is worked out from the first linear layer.
- It checks that the model's number of outputs matches the class list and fails loudly if they don't.
- `models.json` lists the models shown in the app's dropdown. Per model you can override `arch`, `classes`, `input_size`, `mean` and `std`.

## Accuracy

Measured on all 2,100 UC Merced images (`python scripts/evaluate.py path/to/UCMerced_LandUse/Images`):

| Model | Accuracy | Weakest classes |
|---|---|---|
| Finetuned ResNet50 | 99.2% | golfcourse 91% (confused with baseballdiamond), denseresidential 95% |
| Small CNN from scratch | 64.2% | agricultural 21%, storagetanks 21%, freeway 45% |

These numbers include the images the models were trained on, so real-world accuracy will be lower. A held-out split from training would give a fair number.

## Preprocessing

Both models were trained with alphabetical class order (torchvision `ImageFolder`), 224×224 input and mean/std 0.5 normalization. This is set in `models.json`. With ImageNet normalization the ResNet50 drops to 74.8%, so keep these settings matched to training.

## Tests

```bash
pytest -q
```

The tests save dummy ResNets in each checkpoint format and check that the loader reproduces the original model's outputs.

## Team

ML@Purdue Accelerator – object detection group.
