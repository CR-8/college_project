# Research Gap & Proposed Contribution

## Existing Work Summary

| Domain | Maturity | Key Methods | Limitations |
|---|---|---|---|
| Digital Twins for Traffic | Emerging (2019+) | Model-based, IoT integration | Fragmented, no unified state |
| Traffic Volume Prediction | Mature | GCNs, LSTMs, Gradient Boosting | Requires extensive sensor data |
| Accident Risk Prediction | Moderate | Random Forest, Logistic Regression | Rare-event imbalance, no real-time |
| Fleet Intelligence | Moderate | Rule-based, basic ML | No open benchmarks, domain-specific |

## Research Gap

**Gap 1: Multi-source Congestion Integration with Graceful Fallback**
Existing traffic systems rely on a single data source. No published work demonstrates a production-grade fallback chain (API → API → ML model) that guarantees a non-null congestion estimate for every corridor at every poll cycle.

**Gap 2: Combined Traffic + Risk + Mobility State**
Most research treats traffic prediction and accident risk separately. A unified state model that fuses weather, traffic, incidents, and risk into a single scored object (UMI) is absent from the literature.

**Gap 3: What-if Simulation on Live Twin State**
Simulation capabilities exist in traffic modeling (SUMO, MATSim) but are decoupled from live data. A digital twin that branches from the *current live state* for scenario analysis is novel in its integration.

**Gap 4: Provider-Agnostic LLM Interface to a Digital Twin**
While LLM tool calling is well-studied, applying it as a natural language interface to a *live digital twin state* with deterministic tool execution is a new contribution.

## Proposed Publishable Contribution

> **"CityTwin: A Multi-Source Digital Twin Architecture for Urban Corridor Monitoring with Graceful Degradation and ML-Augmented What-If Simulation"**

### Novelty Claims

1. **Architectural contribution:** Graceful degradation chain (Mappls → TomTom → ML heuristics) guarantees state completeness — never a null field.
2. **State management:** Immutable Pydantic-based state with `clone_with_changes()` deep-copy semantics enables safe concurrent simulation on live state.
3. **Integration contribution:** Unified traffic + risk + fleet + weather + LLM interface in a single deployable system.

### Target Venues

| Venue | Type | Fit |
|---|---|---|
| IEEE ITSC (Intelligent Transportation Systems Conference) | Conference | High — applied ITS |
| ACM BuildSys | Conference | Medium — systems focus |
| IEEE ICMLA (Machine Learning and Applications) | Conference | Medium — ML applied |
| Springer Sādhanā (Indian Academy of Sciences) | Journal | High — India-specific context |

### Limitation to Address Before Publication

1. Validate with real (non-synthetic) traffic and accident data
2. Compare against at least one baseline (e.g., ARIMA for traffic, logistic regression for risk)
3. Ablation study: quantify contribution of each fallback source
4. Deployment on real Bengaluru corridors with ground truth collection
