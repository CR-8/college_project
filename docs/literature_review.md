# Literature Review

## Digital Twins for Urban Mobility

Digital twins have emerged as a paradigm for smart city management. The concept — a synchronized virtual replica of a physical system — was first formalized by Grieves (2002) for manufacturing and has since been applied to urban systems.

### Key Papers

| Paper | Contribution | Relevance |
|---|---|---|
| Battarra et al. (2022), "Digital Twin for Urban Traffic Management: A Systematic Literature Review" | Survey of 40+ digital twin implementations for traffic | Establishes the field; identifies gaps in real-time data fusion |
| Tao et al. (2019), "Digital Twin in Industry: State-of-the-Art" | Five-dimension digital twin model (physical, virtual, service, data, connection) | Architecture reference for our 5-agent design |
| Kritzinger et al. (2018), "Digital Twin in Manufacturing" | Classifies digital twins: Digital Model → Digital Shadow → Digital Twin | Our system is a Digital Shadow (manual data flow, automated state update) |
| Schrotter & Hürzeler (2020), "The Digital Twin of the City of Zurich" | 3D city model + IoT integration | Shows real-world digital twin deployment |

## Traffic Prediction

| Paper | Method | Dataset | Our Approach |
|---|---|---|---|
| Zhang et al. (2020), "STGCN: Spatio-Temporal Graph Convolutional Networks" | Graph neural networks on road networks | METR-LA, PeMS | Currently not graph-based; uses corridor-level features |
| Ma et al. (2019), "Traffic Forecasting with LSTM" | LSTM on time-series | Beijing traffic | Single-step XGBoost (simpler, interpretable) |
| Zhu et al. (2022), "LightGBM for Short-Term Traffic Flow Prediction" | Gradient boosting with categorical features | PeMS | XGBoost (comparable to LightGBM for tabular data) |

## Accident Risk Modeling

| Paper | Method | Limitation | Our Improvement |
|---|---|---|---|
| Theofilatos & Yannis (2014), "A review on the effect of traffic and weather characteristics on road safety" | Literature review | No real-time implementation | Real-time risk scoring with live weather + congestion |
| Li et al. (2021), "Real-time crash risk prediction using random forest" | Random Forest + SMOTE | Single-city validation | Threshold-optimized + calibration |
| Chen et al. (2020), "Imbalanced crash risk prediction" | SMOTE + ensemble | Focus on binary only | SMOTE + weighted loss + calibration |

## Fleet Intelligence

| Paper | Contribution | Gap Addressed |
|---|---|---|
| Vujanović et al. (2018), "Vehicle fleet maintenance cost prediction" | Regression models for maintenance cost | Synthetic target (base has no cost data) |
| Karim et al. (2019), "Vehicle health monitoring using IoT data" | Rule-based + ML approach | Rule-based fallback + ML comparison |

## Research Gap

While significant work exists in each individual domain (traffic prediction, accident risk, fleet management), **no existing system combines all three into a unified digital twin with**:

1. Multi-source congestion fallback chain (Mappls → TomTom → ML)
2. Multi-model fleet intelligence (health classification + maintenance regression)
3. What-if scenario simulation on the combined state
4. Provider-agnostic LLM chat interface over the digital twin

CityTwin fills this integration gap.
