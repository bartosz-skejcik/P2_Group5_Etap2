# AIEduYouth (Group 5)

End-to-end analysis of AI tool usage by students in education, with focus on high school and undergraduates.

## Data sources

- Kaggle dataset 1: `aminasalamt/students-ai-usage-and-academic-performance`
- Kaggle dataset 2: `trippinglettuce/college-student-ai-use-in-school`
- Stack Overflow 2025 survey ZIP: `https://survey.stackoverflow.co/datasets/stack-overflow-developer-survey-2025.zip`
- Young People Survey fallback Kaggle dataset: `miroslavsabo/young-people-survey`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place `kaggle.json` in project root (already present) or `%USERPROFILE%\.kaggle\kaggle.json`.

## Run

Full pipeline:

```powershell
python main.py --stage all
```

Short pipeline:

```powershell
python main_short.py
```

Stage-based execution:

```powershell
python main.py --stage download
python main.py --stage prepare
python main.py --stage analyze
python main.py --stage model
python main.py --stage report
```

## Output folders

- `data/raw/`
- `data/processed/`
- `outputs/tables/`
- `outputs/figures/`
- `outputs/models/`
- `reports/`

## Notes

- Pipeline continues if one source is unavailable and logs a warning.
- Both Kaggle datasets are used as primary row-level sources and merged into a canonical schema.
- SO and YPS are used for aggregate enrichment features.
