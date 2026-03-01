## IISE Division

**Group Members:** : *Hansen Wang, Hangzheng Zhou and Changyi Sun*

This repository contains the algorithm code (`solution.py`) and execution results (all `.csv` files excluding `Daily Resident Volume.csv`) for the IISE Division. Since the solving process takes a considerable amount of time (approximately 25 minutes), we have pre-run the model and provided the results for your reference. If you wish to run the code yourself, it is recommended to delete the four generated result files to avoid unexpected errors.

Additionally, as the problem description does not provide specific details regarding medical staff, we have made assumptions regarding the number of staff members, their IDs, and patient IDs (for more details, please refer to `information.md`).

The code is implemented based on our proposed mathematical model, with the following optimizations to facilitate computation:

1. Part 1 of our model involves forecasting the future number of patients for different acuity categories based on historical data. However, to easily verify the logic and feasibility of the final schedules, the actual scheduling in the code is instead based on the original demand data. In Part 1, we also forecast the patient volume for the last 6 months using the data from the first 6 months. We then compare our forecast with the ground-truth data, and the comparison is saved in `Prediction_vs_Actual_Comparison.csv` to validate our forecasting model.
2. To significantly reduce computational complexity and avoid the curse of dimensionality, the 6-month scheduling timeframe is broken down into 13 consecutive bi-weekly (14-day) stages in the code.
3. In real-world scenarios, the primary goal of scheduling is to rapidly find a high-quality feasible solution rather than the absolute mathematical optimal solution. Therefore, we set a solving time limit of 120 seconds per bi-weekly stage in Gurobi. We also enable `model.setParam('MIPFocus', 1)`, directing Gurobi to prioritize finding good feasible solutions quickly instead of spending extensive time proving optimality.

The final nurse schedules and patient assignments can be found in `Part3_Nurse_Schedule_6Months.csv` and `Part3_Patient_Assignment_6Months.csv`, respectively. Please feel free to review them!

If you have any questions or suggestions regarding our model and code, please do not hesitate to contact us!