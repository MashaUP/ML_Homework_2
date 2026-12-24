# What a soccer robot sees

**Two small convolutional networks for the camera of an autonomous soccer robot: one says *what* an object is, the other *where* it is. The first works, the second shows why detectors exist.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10_or_newer-FF6F00?logo=tensorflow&logoColor=white)

| Task | Input | Output | On the test set |
|:--|:--|:--|:--|
| **What** | A crop around the object | Ball, robot, goalpost, goal spot or centre spot | **94.7% correct** |
| **Where** | The whole frame, plus the class to look for | The centre of the object | 112 px of median error |

## What: the classifier

<img src="docs/confusion-matrix.png" width="560" alt="Confusion matrix of the classifier on 1,122 test crops">

Two convolutional layers and one dense layer, 6.9 million parameters, crops resized to 128 × 128. Six objects out of ten are robots, so always answering "robot" would already score 61%: the average recall over the five classes, 91.9%, is the fairer number.

The most common mistakes make sense on a field: small balls taken for robots, and goal spots taken for centre spots, which are the same white mark seen from different places.

The choice comes from a search over 32 configurations (learning rate, batch size, filters, dense units), all listed in [`hyperparameter_results.csv`](processed/hyperparameter_results.csv).

## Where: the localiser

The network reads the frame and a one-hot vector with the class to find, then answers with two numbers between 0 and 1.

| | Mean absolute error | Median error |
|:--|--:|--:|
| Network | **0.135** | **112 px** |
| Always the median position of the class | 0.205 | 172 px |

It learns something real, but 112 pixels in a 640 × 480 frame are too many to kick a ball. One limit is built in: when a frame holds two robots, the same question has two right answers, and the network can only give one. It happens in 961 of the 2,201 frames used, 44%. This is the reason to use a detector (YOLO, SSD) instead of plain regression.

## Data

The [`data/spqr_dataset/`](data/spqr_dataset) folder holds 2,452 frames and their boxes, given by the course. The original annotations are 8,125, but part of the images is missing: 5,466 have their frame and are used, spread over 2,201 frames. The split is 60/20/20 **by image**, so crops of the same frame never end up on both sides.

## Run it

```bash
git clone https://github.com/MashaUP/Soccer_Robot_Vision.git     # about 200 MB to download
cd Soccer_Robot_Vision
pip install -r requirements.txt

python src/evaluate.py               # classifier: accuracy, recall, confusion matrix
python src/evaluate_regression.py    # localiser against the trivial guess
```

Both scripts take a few seconds on a CPU. [`src/main.ipynb`](src/main.ipynb) holds preprocessing, training and parameter search; it was written for TensorFlow 2.10, the last version with GPU support on Windows.

| Saved model | What it is |
|:--|:--|
| `processed/best_mode128.keras` | **The classifier of this page** |
| `processed/final_model_128.h5` | Last epoch of the same training, 92.3% |
| `processed/best_regression_model.h5` | The localiser |
| `processed/best_model_64.keras`, `final_model_64.h5` | First attempts at 64 × 64: they did not learn, kept for the record |

The [report](Report.pdf) quotes 95.7%: that is the validation accuracy of a model from the search, not saved here. The numbers on this page are measured on the test set with the models in the repository.

Machine Learning course, Sapienza University of Rome, 2025/26. By [Andrea Masciarelli](https://github.com/MashaUP), code under the [MIT license](LICENSE); the images belong to their authors.
