# Predictive Warehouse Robot Fleet Optimization

**Deep learning, reinforcement learning and discrete-event simulation**  
MGSC 673 · Individual Deep Learning Project

## Overview

This project investigates whether deep learning can anticipate where picking demand will occur and reposition idle warehouse robots to reduce travel distance without increasing order waiting times. It combines demand forecasting with graph-based warehouse routing, fleet allocation and delivery-aware simulation. An additional experiment extends idle positioning to learned dispatch and multi-pick delivery to investigate end-to-end fulfillment efficiency.

## Key findings

| Experiment | Result |
| --- | ---: |
| Z1 shelf-row forecasting, MLP with MAE vs. historical mean | 40.3% lower MAE |
| Original 30-minute zone forecasting, LSTM vs. historical mean | 29.6% lower MAE |
| Historical replay, forecast-aware two-pick DDQN vs. single-pick Stay | 39.33% less total travel |
| Same historical replay comparison | 13.68% shorter mean fulfillment time |
| Same historical replay comparison | 48.79% fewer delivery trips |
| Same historical replay comparison | 16.69% lower illustrative cost proxy |

**Interpretation:** Predictive idle repositioning alone did not consistently reduce travel and waiting time together. Most of the extended controller's operational gains came from consolidating deliveries; learned dispatch improved upon the capacity-matched heuristic, while forecast input added little incremental benefit in that comparison. Historical replay uses real picking records but simulated robot movements. These results are not measured savings from a deployed warehouse. The low forecasting MAE also partly reflects sparse demand.

## Dataset

[Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company (Furlan de Assis, 2024)](https://data.mendeley.com/datasets/pf2w725pw3/1).

The dataset contains customer orders, picking waves, storage locations, navigation support points and warehouse drawings. The analysis includes 9,143 matched waves across Z1 and Z2 and uses Z1 for robot simulation because navigation points are documented for that floor. Z2 forecasting is fitted separately, not a direct transfer of a Z1 model.

Download the original dataset and extract it into `data/raw/`. The notebook also supports the original ZIP in that directory or the repository root. The required inputs are:

- `Customer_Order.csv`
- `Picking_Wave.csv`
- `Storage_Location.csv`
- `Support_Points_Navigation.csv`

The CAD files, original notebook and layout drawings are useful reference materials but are not runtime requirements. Raw data and generated weights are excluded from version control; consult the dataset source for its license and attribution requirements.

## Methodology

1. **Data preparation:** Join picking records to storage coordinates and estimated wave timestamps. Preserve tied-timestamp groups and chronological splits; fit normalization on training data only. Represent demand by zones and rack-side rows.
2. **Forecasting:** Compare MLP, vanilla RNN, LSTM, GRU and temporal CNN against historical, persistence and calendar baselines. Investigate lookback length, time-window versus wave targets, dropout, weight decay, hurdle networks, MAE/MSE/Huber, weighted and asymmetric objectives, spatial and approximate transport losses, and decision-focused surrogate loss. Select models and ensemble weights using validation data.
3. **Routing and allocation:** Reconstruct the Z1 navigation graph and compute shortest paths using Dijkstra's algorithm. Compare Stay, Depot, historical and forecast-based staging, cost-aware allocation and an idealized perfect-forecast benchmark.
4. **Learned allocation:** Train DQN, Double DQN (DDQN) and PPO policies with and without forecast inputs. Compare zone and row actions while retaining matched dispatch and delivery rules.
5. **Joint dispatch extension:** Use imitation learning and DDQN fine-tuning to rank request, robot, station and single-/two-pick trip candidates. Measure fulfillment from request release through unloading.
6. **Evaluation:** Replay historical demand and run controlled synthetic shifts with disjoint training, validation and test seeds. Compare fleet sizes, station configurations and demand patterns using paired metrics and seed-clustered confidence intervals for synthetic experiments.

## Operational results

The following changes are relative to the single-pick Stay baseline for the validation-selected forecast-aware two-pick DDQN controller. Negative values indicate reductions.

| Metric | Historical replay | Synthetic demand |
| --- | ---: | ---: |
| Total travel distance | -39.33% | -31.20% |
| Mean response time | -15.07% | -8.76% |
| Mean fulfillment time | -13.68% | +16.20% |
| Estimated fulfillment-cost proxy | -16.69% | -21.78% |
| Delivery trips | -48.79% | -35.94% |

Historical results are descriptive comparisons across six configurations of one historical trace. Synthetic experiments show a trade-off: fewer delivery trips reduce travel but can delay delivery of individual requests. The synthetic 95% seed-clustered interval for travel change is [-31.84%, -30.57%], and for mean fulfillment change it is [+14.59%, +17.61%].

The historical capacity-matched comparison is important for isolating AI's contribution:

| Policy | Distance change vs. Stay | Fulfillment change vs. Stay |
| --- | ---: | ---: |
| Heuristic multi-pick | -36.43% | -12.72% |
| Two-pick DDQN without forecast | -39.38% | -13.67% |
| Two-pick DDQN with forecast | -39.33% | -13.68% |

## Repository structure

```text
PRP/
├── Code/
│   └── PRP.ipynb
├── data/
│   ├── raw/                 # Downloaded dataset (local)
│   └── processed/           # Generated intermediate files, if any
├── models/
│   └── wave_delivery/       # Generated checkpoints (local)
├── outputs/
│   └── wave_delivery/
│       ├── figures/         # Generated plots
│       └── results/         # Evaluation tables and reproducibility manifest
├── reports/                 # Project report, if included
├── .gitignore
├── README.md
└── requirements.txt
```

## Run locally

Use Python 3.11. The final notebook was executed on Windows with Python 3.11.18 and PyTorch on CPU.

```powershell
git clone https://github.com/amani-1110/PRP.git
cd PRP
conda create -n prp python=3.11 -y
conda activate prp
python -m pip install -r requirements.txt
python -m ipykernel install --user --name prp --display-name "Python (PRP)"
```

Download the dataset as described above. Open `Code/PRP.ipynb` in VS Code or Jupyter, choose the PRP kernel, restart it and run all cells in order. The notebook creates the generated directories automatically. Full training and simulation are computationally intensive. The requirements file pins the core versions recorded by the notebook; package availability may vary by platform. Use the appropriate PyTorch distribution for your system. No GPU, CAD converter or external API is needed to execute the final notebook.

## Reproducibility

The notebook uses seed 42, deterministic PyTorch operations, CPU execution, chronological historical splits and separate synthetic seeds. It writes package versions and data hashes to `outputs/wave_delivery/results/reproducibility.json`. For an exact local environment snapshot, run `python -m pip freeze` and `conda env export --no-builds` after installation. Exact numerical equality across different software and hardware is not guaranteed.

## Limitations and practical implications

- Order creation timestamps are proxies for picking-wave release times, not observed releases.
- Robot trajectories, payload limits, service times and actual delivery stations are not provided. CC-08 and alternative stations are assumed; two-pick capacity is an experimental configuration.
- CSV coordinate units and CAD units have not been conclusively reconciled. The main scale of 0.0254 metres per graph unit is illustrative and sensitivity-tested.
- Simulation does not establish real operating costs, collision safety, congestion or charging requirements.
- Historical demand is sparse and synthetic demand patterns are assumed. Results do not guarantee deployment performance.

A real deployment would require validating geometry, station eligibility, payload and timing assumptions, then evaluating capacity-matched policies in shadow mode and a controlled pilot. Monitor energy, throughput, average and tail fulfillment times, congestion and worker safety. Prefer a simpler policy when learned control does not provide a material incremental advantage.
