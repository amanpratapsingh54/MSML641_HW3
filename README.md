# IMDb Sentiment Classification using RNN, LSTM, and BiLSTM

THE Repository implements a pipeline for comparing
**RNN**, **LSTM**, and **BiLSTM** architectures on the **IMDb Movie
Review** dataset.

## 📁 Project Structure

    .
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── results/
    │   ├── metrics.csv
    │   ├── summary.csv
    │   └── analysis/
    ├── src/
    │   ├── analyze_results.py
    │   ├── evaluate.py
    │   ├── models.py
    │   ├── preprocess.py
    │   ├── run_experiments.py
    │   └── train.py
    |   └── utils.py
   
    └── README.md

##  Installation

    pip install -r requirements.txt

##  Dataset Setup

Place IMDb dataset under:

    data/raw/

##  Preprocessing

    python src/preprocess.py --data_root data/raw --output_dir data/processed --vocab_size 10000 --seq_lens 25 50 100

##  Model Training

    python src/train.py --model lstm --seq_len 100 --activation tanh --optimizer adam --lr 0.001 --grad_clip 0.0 --batch_size 32 --num_epochs 10 --seed 42

##  Evaluation

    python src/evaluate.py --model bilstm --seq_len 100 --activation tanh --checkpoint <path>

##  Full Experiment Sweep

    python src/run_experiments.py --run

##  Analysis & Plot Generation

    python src/analyze_results.py --csv results/metrics.csv

##  Key Findings

-   BiLSTM with seq_len 100 and tanh activation performed best.
-   LSTM is a strong, computationally cheaper alternative.
-   Gradient clipping helps RNN but slightly harms LSTM/BiLSTM.

##  Report

See `Report.pdf` for full analysis and plots.
