# Final Development Selection and Training

## Recorded results (November 30, 2026)

All final models are fitted using the same 1,380 development grids. The original protocol is unchanged.

| Model | Selected settings | Final training epochs |
|---|---|---:|
| Mean | Training-target mean | Not applicable |
| OLS A/B | Intercept and training-fitted X scaling | Not applicable |
| RF_A | 200 trees; maximum depth 6; minimum leaf size 2; feature fraction 1.0 | Not applicable |
| RF_B | 200 trees; maximum depth 6; minimum leaf size 2; feature fraction 1.0 | Not applicable |
| NN_A | One hidden layer, 16 neurons; alpha 0.01; learning rate 0.001 | 25 |
| NN_B | One hidden layer, 16 neurons; alpha 0.01; learning rate 0.001 | 78 |

The NN stopping epochs are 75 for A and 128 for B. Final training uses the earlier selected best epochs shown above.

The run completed 64 RF tuning fits, 64 NN tuning fits, and 7 final fits (135 total). The NN used 19,303 epoch updates, including the 19,200 candidate-search updates.

Candidate rankings, epoch-300 scores, and duration decisions were checked against the saved data and the frozen notebook-14 function. Reloading all seven saved models reproduces their development predictions. Earlier experiment files and the original notebook-14 protocol are unchanged.

**Interpretation:** These choices follow the fixed development-only procedure. The candidate scores were used for selection, and the final-fit error table uses training rows. Neither is final-test performance. There is no new conclusion about layout improving prediction in the reserved area yet.

**Current status:** Final parameter selection and training are complete. Holdout evaluation remains pending. Saved models, scalers, feature order, and fingerprints are ready for that later stage.

AI assistance: Codex drafted the code, performed training and verification, and summarized the results.
