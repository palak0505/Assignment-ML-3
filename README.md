# ML Assignment 3 – MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10

Roll number: M26MAC006 (seed = 26006, used for the stratified 45k/5k train/validation split)

## Folder layout
```
assignment3.ipynb       full notebook that was run (Q1–Q4, GPU on Kaggle)
common_setup.py         shared setup: imports, seed, data split, helpers, MLP/CNN models
Q1/  q1_code.py  figs/  results.md
Q2/  q2_code.py  figs/  results.md
Q3/  q3_code.py  figs/  results.md
Q4/  q4.py (standalone, CPU)  q4_notebook_cells.py  figs/  results.md  q4_log.txt
report.pdf              the report (official CVPR LaTeX template, compiled)
report.md               the same report as Markdown
cvpr_report/            LaTeX source of report.pdf (main.tex, cvpr.sty, figs/)
assignment_questions/   the question sheet
```
Each `Qx/qx_code.py` holds the same code as that question's cells in the notebook. They share variables, so run them in order after `common_setup.py`, in one Python session or notebook: Q2 and Q3 reuse the MLP and CNN trained in Q1.

## Environment
Python 3, PyTorch, torchvision, scikit-learn, NumPy, pandas, Matplotlib.

## How to run
- **Everything:** open `assignment3.ipynb` in Kaggle or Colab with a GPU and the internet on, then Run All. CIFAR-10 downloads automatically.
- **Q4 only (CPU):** download CIFAR-10 (python version), extract it, and run from this folder:
  ```
  python Q4/q4.py path/to/cifar-10-batches-py
  ```
