# Training the ISL alphabet model

The app's built-in classifier recognizes static ISL fingerspelled alphabet
handshapes (A–Z). It does not translate full ISL sentences or moving signs.
MediaPipe extracts hand landmarks; the classifier is trained separately from
labeled examples.

The training script uses the [RealSign ISL alphabet dataset](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset),
which is published under CC0-1.0. Download and extract `Dataset.zip`, then run
from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\train_isl_model.py --dataset-dir C:\path\to\extracted\Dataset
```

The script extracts MediaPipe landmarks from the training and testing splits,
trains a 63-feature classifier, prints held-out test accuracy, and saves
`models\isl_alphabet.joblib`. The app can load it with **Reload Model**.
The images are not included in this repository.

For a quick pipeline check, add `--max-per-class 5`. Omit that option for
full training and evaluation.
