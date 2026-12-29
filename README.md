# Virtual Temperature Sensor for Electric Motors

Estimating the permanent magnet temperature of an electric motor from electrical, mechanical and cooling signals, using machine learning.

> **Project status:** Complete. The chosen model (GRU) reaches an RMSE of **6.41 °C** on 11 unseen test sessions. The hot-zone target is met, the overall target of 5 °C is not.

**Full analysis with code and outputs:** [motor_temperature_virtual_sensor.ipynb](motor_temperature_virtual_sensor.ipynb)

## Contents

- [Overview](#overview)
- [Industrial problem](#industrial-problem)
- [Results](#results)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Key design decisions](#key-design-decisions)
- [Feature engineering](#feature-engineering)
- [Models](#models)
- [Evaluation](#evaluation)
- [Project roadmap](#project-roadmap)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Credits and licence](#credits-and-licence)
- [Author](#author)

## Overview

| Item | Details |
|---|---|
| **Goal** | Predict magnet temperature (`pm`, in °C) without a physical sensor on the rotor |
| **Problem type** | Regression on time-series sensor data |
| **Data** | 185 hours of real test bench recordings, sampled at 2 Hz |
| **Models** | Ridge, Random Forest, LightGBM, GRU |
| **Main metric** | RMSE on test sessions the model has never seen |
| **Final output** | Estimated temperature, safety margin and overheating alert |
| **Format** | One Jupyter Notebook containing the complete workflow |

**Main question:** can magnet temperature be estimated accurately on test sessions the model has never seen?

## Industrial problem

Overheating can damage a motor's magnets and winding insulation. The magnets sit on the spinning rotor, so measuring their temperature directly is difficult and expensive in normal use.

A virtual sensor estimates this temperature from signals that are easier to measure. It can help to:

- warn operators before a motor overheats
- use more of the motor's capacity safely
- reduce the need for special rotor sensors
- support condition-based maintenance decisions

This project is inspired by my apprenticeship in the motor assembly and press shops at Siemens, Nashik. It uses public data only. It does not use Siemens data and is not affiliated with Siemens.

## Results

Scores on **11 test sessions that no model saw during training**. The GRU was chosen beforehand, using cross-validation on the other 58 sessions.

| Model | RMSE (°C) | MAE (°C) | R² | Max error (°C) | Hot-zone RMSE (°C) |
|---|---|---|---|---|---|
| Mean prediction | 18.83 | 15.68 | -0.26 | 52.10 | 39.43 |
| Ridge | 8.49 | 6.40 | 0.74 | 44.44 | 9.28 |
| Random Forest | 7.61 | 5.92 | 0.79 | 24.63 | 9.04 |
| LightGBM (tuned) | 6.92 | 5.26 | 0.83 | 27.67 | 6.94 |
| **GRU** | **6.41** | **4.85** | **0.85** | **31.24** | **5.81** |

The hot zone is a magnet temperature of 90 °C or more.

| Target set before modelling | Result | Met? |
|---|---|---|
| RMSE below 5 °C | 6.41 °C | No |
| Hot-zone RMSE below 7 °C | 5.81 °C | Yes |
| Clearly better than the baselines | 6.41 against 18.83 and 8.49 °C | Yes |

### Main findings

- **The split decides the story.** With rows split at random, LightGBM appears to reach 2.01 °C. With whole sessions held out, the same model reaches 6.76 °C (cross-validation).
- **Thermal memory is essential.** Without the moving averages, LightGBM's cross-validation RMSE rises from 6.63 to 11.37 °C.
- **Torque adds almost nothing**, probably because the current `i_q` carries nearly the same information.
- **The model reads too low when the motor is hot**, by 4.3 °C on average above 90 °C.
- **A safety margin matters.** At a 90 °C demonstration limit, the plain prediction noticed 6 of 20 hot periods. Adding a 10.3 °C margin noticed all 20, but about 70% of warning rows were false alarms.

### Heating behaviour

The magnet (`pm`) heats and cools much more slowly than the stator winding.

![Heating curves of two sessions](Output/heating_curves.png)

### Error in each test session

![RMSE per test session](Output/test_error_by_session.png)

### Best and worst sessions

![Actual and predicted temperature](Output/best_and_worst_sessions.png)

### What LightGBM relies on

SHAP values for the tuned LightGBM model, not the GRU.

![SHAP importance](Output/shap_importance.png)

### Safety margin

![Upper temperature limit on the hottest test session](Output/safety_margin.png)

## Dataset

**Source:** [Electric Motor Temperature on Kaggle](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)

| Property | Value |
|---|---|
| File | `measures_v2.csv` (about 300 MB) |
| Columns | 13 |
| Rows | About 1.33 million (185 hours at 2 Hz) |
| Motor | Permanent magnet synchronous motor (PMSM), prototype |
| Recorded by | LEA department, Paderborn University |
| Licence | CC BY-SA 4.0 |

### Columns

| Column | Description | Role |
|---|---|---|
| `u_d`, `u_q` | Voltage components in d/q coordinates | Input |
| `i_d`, `i_q` | Current components in d/q coordinates | Input |
| `motor_speed` | Motor speed (rpm) | Input |
| `torque` | Motor torque | Input, also tested without it |
| `coolant` | Coolant temperature (°C) | Input |
| `ambient` | Ambient temperature (°C) | Input |
| `stator_winding`, `stator_tooth`, `stator_yoke` | Stator temperatures (°C) | EDA only |
| `profile_id` | Measurement session ID | Splitting only |
| `pm` | Permanent magnet temperature (°C) | **Target** |

The stator temperatures are not used as inputs. They are closely related to the target and would make the task unrealistically easy.

## Architecture

```mermaid
flowchart TD
    A["Kaggle CSV<br/>13 columns, 2 Hz"] --> B["Data audit, cleaning and EDA<br/>Checked session by session"]
    B --> C["Feature engineering<br/>Power, losses, thermal memory"]
    C --> D["Downsampling<br/>About one row every 10 seconds"]
    D --> E["Split by session<br/>Test sessions stay unseen"]
    E --> F["Baselines<br/>Mean, Ridge"]
    E --> G["Tree models<br/>Random Forest, LightGBM"]
    E --> H["Sequence model<br/>GRU"]
    F --> I["Evaluation and explanation<br/>RMSE, hot-zone error, SHAP"]
    G --> I
    H --> I
    I --> J["Overheating alert<br/>Temperature, safety margin, warning"]
```

The same flow is also available as an [image](motor_temperature_project_architecture.png).

## Key design decisions

### 1. Split by session, not by row

Neighbouring rows are recorded 0.5 seconds apart and are almost identical. A random split would place near-copies of the training data in the test set and give falsely high scores. Complete sessions are therefore held out using `profile_id`. The notebook will show both approaches side by side.

### 2. Give the model thermal memory

A motor heats up and cools down slowly, so its temperature depends on past load as well as current load. Moving averages over several time spans capture this. They use past values only and are calculated separately for each session.

### 3. Focus on the hot zone

Underestimating the temperature of a hot motor is the most dangerous error. Accuracy at high temperatures is therefore reported separately from the overall score.

## Feature engineering

| Feature group | Examples | Reason |
|---|---|---|
| Electrical magnitude | `sqrt(i_d² + i_q²)`, `sqrt(u_d² + u_q²)` | Overall current and voltage level |
| Power | Electrical and mechanical power | Shows how hard the motor is working |
| Loss estimates | Current squared, speed squared | Related to copper and iron losses, which create heat |
| Cooling | Coolant minus ambient temperature | Describes cooling conditions |
| Thermal memory | Moving averages over several time spans | Captures slow heating and cooling |

## Models

| Model | Purpose |
|---|---|
| Mean prediction | Simplest possible reference |
| Ridge regression | Linear baseline |
| Random Forest | Non-linear baseline |
| LightGBM | Main tabular model, tuned with Optuna |
| GRU | Deep learning comparison on time windows |

The final model is selected using cross-validation on the training sessions. The test sessions are used once, at the end.

## Evaluation

| Metric | What it shows |
|---|---|
| **RMSE** (°C) | Typical error, with larger errors counting more (main metric) |
| **MAE** (°C) | Average error |
| **R²** | Share of temperature variation explained |
| **Maximum error** (°C) | Worst case |
| **Hot-zone RMSE** (°C) | Accuracy at high temperatures |
| **RMSE per session** | Consistency across different driving cycles |
| **Alert recall and precision** | Missed and false overheating warnings |

## Project roadmap

### Phase 1: Understand the data

- [x] **Step 1. Business problem:** explain overheating, its cost and the success criteria
- [x] **Step 2. Setup and loading:** import libraries, load the CSV and reduce memory use
- [x] **Step 3. Data audit:** check missing values, duplicates, ranges and session lengths
- [x] **Step 4. EDA:** plot distributions, correlations, heating curves and the speed–torque map

**Done when:** the main causes of motor heating can be explained from the data.

### Phase 2: Prepare the data

- [x] **Step 5. Cleaning:** correct sensor errors while keeping real extreme values
- [x] **Step 6. Feature engineering:** add magnitudes, power, loss estimates and moving averages
- [x] **Step 7. Downsampling:** keep about one row every 10 seconds, after creating the moving averages (about 67,000 rows)
- [x] **Step 8. Splitting:** hold out test sessions and use GroupKFold on the rest

**Done when:** no session appears in both the training and test sets.

### Phase 3: Build the models

- [x] **Step 9. Baselines:** mean prediction and Ridge regression
- [x] **Step 10. Tree models:** Random Forest and LightGBM
- [x] **Step 11. Tuning:** tune LightGBM with Optuna, using training sessions only
- [x] **Step 12. Sequence model:** train a small GRU on time windows
- [x] **Step 13. Ablation study:** remove torque, then thermal memory, and measure the effect

**Done when:** one model has been chosen using cross-validation.

### Phase 4: Prove it works

- [x] **Step 14. Final test:** report all metrics once on the unseen sessions
- [x] **Step 15. Error analysis:** examine errors by session, speed and hot zone
- [x] **Step 16. Explainability:** use SHAP and compare the findings with motor physics
- [x] **Step 17. Safety margin:** add an upper temperature limit to each prediction
- [x] **Step 18. Overheating alert:** set a demonstration limit and count missed and false alarms

**Done when:** the size of the error, and the conditions where the model should not be trusted, are clear.

### Phase 5: Publish

- [x] **Step 19. Conclusion:** summarise results, limitations and next steps
- [ ] **Step 20. GitHub:** publish the notebook, README, key charts and `requirements.txt`

**Done when:** another person can run the notebook from start to finish using this README.

## Repository structure

```text
.
├── motor_temperature_virtual_sensor.ipynb   # Complete workflow
├── README.md                                # Project documentation
├── requirements.txt                         # Python libraries
├── .gitignore                               # Keeps the dataset out of Git
├── motor_temperature_project_architecture.png
├── Output/                                  # Key charts and HTML copy
└── data/
    └── measures_v2.csv                      # Downloaded from Kaggle, not uploaded
```

The dataset is not included because it is larger than GitHub's 100 MB file limit.

## How to run

The project was run with **Python 3.12**.

1. Download or clone this repository.
2. Download `measures_v2.csv` from [Kaggle](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) and place it in the `data/` folder.
3. Install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Open the notebook:

   ```bash
   jupyter notebook motor_temperature_virtual_sensor.ipynb
   ```

5. Select **Run All** to run every cell in order. A full run took about 35 minutes on a laptop CPU, mostly for tuning and GRU training.

A GPU is not required. Neural network results can differ slightly between runs and computers.

**Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, LightGBM, Optuna, SHAP, PyTorch and Jupyter.

## Limitations

- The data comes from **one prototype motor on a test bench**. Results may not transfer to other motors without new data.
- The dataset has **no failure labels**. The project predicts temperature and overheating risk, not motor failure.
- The overheating limit is for demonstration only. A real limit must come from the motor manufacturer.
- The model is a portfolio project and has not been validated for safety-critical use.
- The model is less reliable in the first 30 minutes of a session and at very low speed.
- The 11 test sessions were chosen by hand and are hotter on average than the training sessions.
- Data exploration and cleaning rules used all sessions, including the test sessions.
- The GRU test result comes from one random seed, and the GRU was not tuned.

## Future work

- Tune the GRU and combine several random seeds
- Penalise underestimates more, to reduce hot-zone errors and false alarms
- Test the approach on data from other motors
- Predict stator temperatures together with magnet temperature
- Compare the model with a physics-based thermal model
- Test whether the model is small and fast enough to run on a motor controller

> W. Kirchgässner, O. Wallscheid and J. Böcker, "Estimating Electric Motor Temperatures with Deep Residual Machine Learning," *IEEE Transactions on Power Electronics*, 2021.

## Author

**Pranav Barhate**
Master's student in AI and Data Science, with a background in mechanical engineering
