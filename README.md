# Independent CNN Project - Dice Face Classification
Computer Vision, 2026-2

## Setup
    pip install -r requirements.txt
Place your dice photos (named like die2_four_desk_lamp_003.jpg) in `data/raw/<class>/`.

## Run order
    python -m src.data                      # create train/val/test split
    python -m src.part_a_numpy_cnn          # Part A: NumPy forward pass
    python -m src.model                     # layer shapes + parameter count
    python -m src.train --name baseline
    python -m src.train --name bn --bn
    python -m src.evaluate --name bn --bn
    python -m src.predict some_image.jpg --name bn --bn

## Results
(Fill in: table of val accuracy per model, test accuracy of the selected model, figures from `results/`.)

## Dataset and references
(Cite TrashNet and any tutorials/resources used.)

## AI assistance disclosure
(Describe honestly how AI was used, e.g. explaining concepts, debugging errors. Core code written by me.)
