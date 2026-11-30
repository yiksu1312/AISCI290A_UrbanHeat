# Start here

1. Read [README.md](README.md) for the question, data, final comparison and results.
2. Open [urban_heat.py](urban_heat.py). Its ten numbered sections follow the main workflow from raw pixels to final error maps.
3. Run from the project folder:

```powershell
.\.venv\Scripts\python.exe urban_heat.py --output reports/my_final_run --verify-reference
```

Use a new output directory for each run. Instructions for a new environment and a guide to the generated files are in [docs/RUNNING.md](docs/RUNNING.md).

The [notebook index](notebooks/README.md) maps the original research steps. Notebooks 02–03 explain feature construction; 14–16 explain final rules, selection, training and evaluation. Earlier exploratory notebooks remain available with their saved outputs. AI assistance is described in [the separate disclosure](docs/AI_USE_DISCLOSURE.md).
