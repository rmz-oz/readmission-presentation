# Predicting 30-day hospital readmission

CSE 412 Healthcare AI, final project. We reproduce the pipeline from James (2026) on real hospital data (Diabetes 130-US Hospitals, 101,766 stays), identify where it fails, and measure each fix on the same test patients.

**[Open the slides](https://rmz-oz.github.io/readmission-presentation/)**

Use the arrow keys or click to move through the slides. A [PDF version](https://rmz-oz.github.io/readmission-presentation/slides.pdf) is also available.

## Code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rmz-oz/readmission-presentation/blob/main/walkthrough.ipynb)

- [`paper_pipeline.py`](paper_pipeline.py): the code printed in the paper. Only the scikit-learn imports are corrected.
- [`improved_pipeline.py`](improved_pipeline.py): the same model on real data, with our fixes.
- [`walkthrough.ipynb`](walkthrough.ipynb): both compared step by step, with results.

| Problem in the paper's code | Our fix | Change |
|---|---|---|
| 1. The same patient is in training and test | Split by patient | [commit](https://github.com/rmz-oz/readmission-presentation/commit/f15d6ae0cd86239b83a95a9d57066614f522f6c2) |
| 2. The 0.50 threshold flags almost no one | Choose it on validation patients | [commit](https://github.com/rmz-oz/readmission-presentation/commit/2d25604f27b01dc8cf4853d0e252ef4bd2b1a57c) |
| 3. Risk tiers are fixed at 0.70 and 0.40 | Size them to aftercare capacity | [commit](https://github.com/rmz-oz/readmission-presentation/commit/2d25604f27b01dc8cf4853d0e252ef4bd2b1a57c) |
| 4. Codes are read as numbers | Categories and ICD-9 chapters | [commit](https://github.com/rmz-oz/readmission-presentation/commit/768a81446996e5c83f8a85f702756fa739cc45a9) |
| 5. SHAP sees a different matrix and stops with an error | Dense matrix, correct feature names | [commit](https://github.com/rmz-oz/readmission-presentation/commit/f8c3a452c44ead0b0accc995e8475aff85c8d1a5) |

Results on the same test patients:

| | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Paper's code | 0.669 | 0.6% | 57.1% | 0.011 |
| With our fixes | 0.674 | 46.9% | 20.3% | 0.283 |

Recall rises because the threshold moves from 0.50 to 0.14. The model itself is the same.

To run it, install the packages and start the script. The data is downloaded on the first run.

```
pip install -r requirements.txt
python improved_pipeline.py
```

## Speaker notes

| Slides | Presenter | Notes |
|---|---|---|
| 1, 2, 9 | Ramiz Özdemir | [PDF](https://rmz-oz.github.io/readmission-presentation/speaker-notes/04-ramiz-ozdemir.pdf) |
| 3, 4 | İbrahim Ethem Göztok | [PDF](https://rmz-oz.github.io/readmission-presentation/speaker-notes/01-ibrahim-ethem-goztok.pdf) |
| 5, 6 | Alptuğ Bozkurt | [PDF](https://rmz-oz.github.io/readmission-presentation/speaker-notes/02-alptug-bozkurt.pdf) |
| 7, 8 | Recep Buğra Sarıkaya | [PDF](https://rmz-oz.github.io/readmission-presentation/speaker-notes/03-recep-bugra-sarikaya.pdf) |
| 10, 11 | Kaan Mert Öztürk | [PDF](https://rmz-oz.github.io/readmission-presentation/speaker-notes/05-kaan-mert-ozturk.pdf) |
| 12 to 15 | Deha Ergin | [PDF](https://rmz-oz.github.io/readmission-presentation/speaker-notes/06-deha-ergin.pdf) |

## Reference

James, J. P. (2026). Employing AI-driven predictive analytics to enhance patient outcomes and streamline healthcare processes. *Frontiers in Artificial Intelligence*, 9, 1947926. https://doi.org/10.3389/frai.2026.1947926

The paper and its code are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Data: Strack et al. (2014), [Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository, CC BY 4.0.
