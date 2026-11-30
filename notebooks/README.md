# Research notebooks

The finalized 290A workflow is [urban_heat.py](../urban_heat.py). Use the [running guide](../docs/RUNNING.md) for a fresh full run. These 17 notebooks preserve the research sequence and saved results; the dated statements describe the stage when each experiment was performed. Holdout evaluation is now complete in notebook 16.

| Number | Notebook | Contents |
|---|---|---|
| 00 | [Project Overview](00_Project_Overview.ipynb) | Question and project overview |
| 01 | [Data Setup](01_Data_Setup.ipynb) | Cached sources, dates and coordinates |
| 02 | [Grid Check and Temperature](02_Grid_Check_and_Temperature.ipynb) | Native-pixel overlap weighting and grid checks |
| 03 | [City Data and Features](03_City_Data_and_Features.ipynb) | City features, quality rules and spatial split |
| 04 | [Baseline Models](04_Baseline_Models.ipynb) | Mean baseline and OLS A/B |
| 05 | [Random Forest](05_Random_Forest.ipynb) | Nested spatial Random Forest comparison |
| 06 | [Layout Comparison](06_Layout_Comparison.ipynb) | Matched layouts among 629 vegetated development cells |
| 07 | [Layout Reliability Check](07_Layout_Reliability_Check.ipynb) | Label-confidence and matched-sample reliability |
| 08 | [Reference Image Review](08_Reference_Image_Review.ipynb) | Historical aerial / same-date image review |
| 09 | [Vegetation Definition Sensitivity](09_Vegetation_Definition_Sensitivity.ipynb) | Crop-inclusive layout sensitivity |
| 10 | [Crop Layout Prediction](10_Crop_Layout_Prediction.ipynb) | Prediction sensitivity to including crops |
| 11 | [Simple Neural Network](11_Simple_Neural_Network.ipynb) | Small neural network with fixed duration |
| 12 | [Neural Network Early Stopping](12_Neural_Network_Early_Stopping.ipynb) | Early stopping with patience 20 |
| 13 | [Longer Patience](13_Longer_Patience.ipynb) | Longer patience 50 |
| 14 | [Final Experiment Plan](14_Final_Experiment_Plan.ipynb) | Frozen final experiment rules |
| 15 | [Final Parameter Selection and Training](15_Final_Parameter_Selection_and_Training.ipynb) | Development-only final parameter selection and fitting |
| 16 | [Final Holdout Evaluation](16_Final_Holdout_Evaluation.ipynb) | Frozen-model final holdout evaluation and maps |

For a short walkthrough, read 02–03 for data construction, 04 for the basic fit/predict comparison, and 14–16 for final rules, training and testing. Notebooks 06–13 document exploratory questions and limitations.

Markdown cleanup preserved code cells, execution counts and outputs. The change record is included in `reports/final_integration_audit/`; original text snapshots remain in the local archive. Historical whole-file checks refer to those original notebook revisions; use the consolidated script for a fresh final run. AI assistance is documented in [the separate disclosure](../docs/AI_USE_DISCLOSURE.md).
