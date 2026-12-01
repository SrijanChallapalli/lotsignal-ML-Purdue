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

## Assumptions to double-check against training

| Setting | Default | Change in |
|---|---|---|
| Class order | alphabetical (torchvision `ImageFolder` order) | `classes` in `models.json` |
| Input size | 224×224 | `input_size` |
| Normalization | ImageNet mean/std | `mean`, `std` |

If the predictions look shuffled (e.g. beaches predicted as "harbor"), class order is the first thing to check.

## Tests

```bash
pytest -q
```

The tests save dummy ResNets in each checkpoint format and check that the loader reproduces the original model's outputs.

## Team

ML@Purdue Accelerator – object detection group.
