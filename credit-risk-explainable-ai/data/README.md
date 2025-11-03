# Data Directory

## Download Instructions

This project uses the LendingClub Loan Data dataset (2007-2018).

### Step 1: Download from Kaggle

1. Go to: [LendingClub Loan Data on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
2. Click "Download" (you'll need a free Kaggle account)
3. Extract the downloaded ZIP file

### Step 2: Place the Data

Copy `accepted_2007_to_2018Q4.csv` into this `data/` directory.

Your directory structure should look like:
```
data/
├── README.md (this file)
└── accepted_2007_to_2018Q4.csv (1.68 GB)
```

### File Information

- **File:** `accepted_2007_to_2018Q4.csv`
- **Size:** ~1.68 GB
- **Rows:** 1.3+ million loan records
- **Columns:** 150+ features

### Note

The CSV file is not included in this repository due to its large size. It's listed in `.gitignore` and must be downloaded separately.

### Alternative Data Sources

If Kaggle is unavailable, you can find similar LendingClub datasets at:
- LendingClub's public statistics page (historical)
- UCI Machine Learning Repository
- Other public financial datasets

## Data Dictionary

For feature descriptions, see:
- [LendingClub's Data Dictionary](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (on Kaggle page)
- The EDA section of the Jupyter notebook
