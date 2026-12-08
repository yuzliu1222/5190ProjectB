# Our best model and its training data (leaderboard 0.7855)

Model: TF-IDF word + character n-grams, logistic regression, url_train weight 6 (leaderboard 0.7855).
The model files are in this folder (copied from `LR_TFIDF_2025_all_w6`).

## Files

| File | Rows | Columns | What it is |
|---|---|---|---|
| `url_train.csv` | 4,800 | `url` | Training links given by the course |
| `extra_train_2025.csv` | 20,196 | `url`, `month` | Links we scraped with `scrape_urls.py`, all from 2025 |
| `merge_train.csv` | 24,996 | `url` | `url_train.csv` followed by `extra_train_2025.csv` (first 4,800 rows are url_train) |

There are no duplicate links inside any file, and no link of `extra_train_2025.csv` is in `url_train.csv`.
`merge_train.csv` is row by row the same as `../merge_train_2025_all.csv`, the file the model was trained on.

## What is inside

| | Fox News | NBC shopping (`/select/`) | NBC news | Total |
|---|---|---|---|---|
| `url_train.csv` | 2,422 | 2,235 | 143 | 4,800 |
| `extra_train_2025.csv` | 9,996 | 3 | 10,197 | 20,196 |
| `merge_train.csv` | 12,418 | 2,238 | 10,340 | 24,996 |

`extra_train_2025.csv` has 850 Fox links and 850 NBC links for every month from 2025-01 to 2025-12,
except Fox in 2025-11, which has 646 (the scraper found no more new links for that month).

## How extra_train_2025.csv was collected

It was collected in two runs of `scrape_urls.py`
(in `Lecture_file/final_project/Proj B Template/data_collection`):

| Run | Links | Setting | Original file |
|---|---|---|---|
| 1 | 3,600 | 150 per website per month; the 2025 rows of the 2018-2026 by-month file | `../extra_train_2025_only.csv` |
| 2 | 16,596 | 700 more per website per month, links of run 1 skipped | `../extra_train_2025_new.csv` |

In both runs these pages were skipped: `/video/`, `/author/`, `/slideshow/`, `/category/`, `/person/`,
and the NBC shopping sitemaps (so almost no `/select/` links). Links already in `url_train.csv` were skipped.

## Model files in this folder

| File | What it is |
|---|---|
| `model.py`, `preprocess.py`, `model.pt` | The three files we submitted (leaderboard 0.7855) |
| `train_v2.py` | Training script. Defaults: the two csv files of this folder, `--url-weight 6` |
| `train_log.txt` | Output of the training run |

## How the model was trained

Run inside this folder:

```
python train_v2.py
```

This is the same as `python train_v2.py --csv ./url_train.csv --extra-csv ./extra_train_2025.csv --url-weight 6 --output ./model.pt`.
The script chose C = 8 on the validation split.

Check (2026-12-06): we ran this command again in this folder and compared the result with the submitted
`model.pt`. All three tensors (`idf`, `linear.weight`, `linear.bias`) are exactly identical,
so `model.pt` can be reproduced from the data in this folder.

## Leaderboard results with this data

| Model | Folder | Leaderboard |
|---|---|---|
| LR, url_train weight 6 | this folder (copy of `LR_TFIDF_2025_all_w6`) | 0.7855 |
| LR, url_train weight 3 | `LR_TFIDF_2025_all_w3` | 0.78475 |
| LR, url_train weight 1 | `LR_TFIDF_2025_all` | 0.779 |
| Transformer (HW4 style) | `Transformer_HW4_style/submit_2025_all` | 0.775 |

The difference between weight 3 and weight 6 (0.00075) is about 12 of the 16,000 test links.
