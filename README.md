# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: https://huggingface.co/Devashree2106/lakeshore-ticket-sorter
Space: none, fallback used. "I did not create a Space because I ran out of time"

## What it does
Sorts Lakeshore Bike Share support messages into four queues (billing,
bike_fault, station, account). It compares a fine-tuned DistilBERT with two
baselines (most common label, TF-IDF with logistic regression) on small
training samples, and has a Gradio demo.

## How to run it
    conda env create -f environment.yml
    conda activate lab09-fine-tune-and-publish
    python run_experiments.py   # about 30 minutes on a CPU, writes reports/
    python evaluate.py          # learning curve
    python run_final.py         # test scores, confusion matrix, saves model/
    python share.py             # model card
    python app.py               # local demo
    python -m pytest

`model/` is not in GitHub. Recreate it with `python run_final.py`.
To run the app from the Hub instead:
`set MODEL=**your-username**/lakeshore-ticket-sorter` then `python app.py`
(PowerShell: `$env:MODEL = "..."`). The video `reports/demo.mp4` shows this.

## Data and split
`tickets_data.py` (given, unchanged) makes 1,200 invented messages. One
stratified 60/20/20 split (720 / 240 / 240) with a fixed seed. About one
message in eight is vague, so no model can reach 100%.

## Methods
Every method uses the same sampled training rows (50, 150, 400) and the same
240 validation rows, over seeds 0, 1 and 2.
- Baselines: most common label; TF-IDF with logistic regression.
- DistilBERT, two ways: head only (lr 3e-3, 15 epochs) and whole model
  (lr 1e-4, 5 epochs).
- Settings were chosen on validation rows, on one seed and 50 rows. Tried:
  head only 1e-3 and 3e-3 (tie); whole model 2e-5 (0.48, too small),
  5e-5 (0.75) and 1e-4 (0.79). TF-IDF was not tuned.

## Results
Validation accuracy, mean (min to max) over 3 seeds:

| n | Whole model | TF-IDF | Head only | Most common |
|---|---|---|---|---|
| 50 | 0.793 (0.779-0.808) | 0.679 (0.646-0.721) | 0.674 (0.621-0.725) | 0.288 |
| 150 | 0.908 (0.904-0.912) | 0.864 (0.854-0.871) | 0.782 (0.767-0.796) | 0.288 |
| 400 | 0.907 (0.896-0.921) | 0.875 (0.871-0.879) | 0.839 (0.825-0.858) | 0.288 |

Curve: `reports/learning_curve.png`. Confusion matrix:
`reports/confusion_matrix.png`. Final scores (400 training rows, seed 0,
test rows scored once): whole model 0.8875 accuracy and 0.891 macro F1; TF-IDF
0.833 and 0.835; most common 0.292 and 0.113. Details in `reports/final.json`
and `REPORT.md`.

## Your own 40 messages
`data/own_messages.csv`, ten per queue, scored once. Whole model 0.95, TF-IDF
0.825, most common 0.25. My messages have no vague ones, so this is not
directly comparable with the test score.

## Publishing
Model and model card: public Hugging Face model repository (link above).
No Space was deployed (fallback). The app runs from the published model.  No token is stored in the repository.  demo video: https://drive.google.com/file/d/1ul_ytTj5yEoxN5Oe1mJpittwOMETsjel/view?usp=drive_link  Screenshot: reports/app_from_hub.png

## Tests
`python -m pytest`. Covers: split sizes and no overlap (parametrized over
seeds), sampling, TF-IDF beats most common, tokenization, freezing the body,
head-only training leaves the body unchanged, full fine-tuning changes the
body, same seed repeats a run, and memorizing a tiny batch.

## Limitations
The training text is invented from a few sentence patterns, so scores can be
higher than with real customers. The test result is one run on one seed. Only
40 own messages. The app always picks a queue, even for messages that say
nothing.  A spelling slip can flip the answer: "makijng" gave station at 95%, but the correct spelling gave bike_fault.