# Start here

1. Read [README.md](README.md) for the question, data, final comparison and results.
2. Open [urban_heat.py](urban_heat.py). Its ten numbered sections follow the main workflow from raw pixels to final error maps.
3. Run from the project folder:

```powershell
.\.venv\Scripts\python.exe urban_heat.py --output reports/my_final_run --verify-reference
```

Use a new output directory for each run. Instructions for a new environment and a guide to the generated files are in [docs/RUNNING.md](docs/RUNNING.md).

The [project README](README.md#files-to-use) links to the folder containing the eight notebooks. Notebook 02 explains feature construction, 03 shows OLS and Random Forest, 07 covers final rules and training, and 08 evaluates holdout. Notebooks 04-06 retain the matching and sensitivity experiments. AI assistance is described in [the separate disclosure](docs/AI_USE_DISCLOSURE.md).
