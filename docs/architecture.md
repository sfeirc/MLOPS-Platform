# Architecture, lineage, and lifecycle

## Runtime architecture

```mermaid
flowchart TB
    subgraph Build[Offline control plane]
      V[Data contract + SHA-256 version] --> FP[Feature pipeline]
      FP --> TR[Trainer]
      TR --> ET[(Experiments)]
      TR --> MR[(Registry)]
      MR --> QR[Gate report]
    end
    subgraph Serve[Online data plane]
      DM[Environment manifest] --> API[FastAPI runtime]
      API --> PM[Prometheus metrics]
      API --> IE[(Inference events)]
      IE --> DD[Drift detector]
      DD --> RC[Retraining controller]
    end
    QR -->|staging + explicit approval| DM
    QR -->|reject| MR
    RC --> V
```

The single-node reference stores experiments, model state, events, and monitoring data in SQLite.
Artifacts and environment manifests are files. Deployment validates artifact checksums before an
atomic manifest replacement, so a reader observes either the old complete manifest or the new one.

## Data and feature lineage

```mermaid
flowchart LR
    S[Seed + generator version] --> CSV[Content-addressed CSV]
    CSV --> VR[Validation JSON]
    CSV --> SPLIT[Seeded stratified split]
    SPLIT --> STAT[Training means and scales]
    STAT --> FEAT[credit-features-v1.0.0]
    FEAT --> M[weights.npz]
    CSV --> MAN[Dataset manifest]
    MAN --> RUN[Experiment run]
    FEAT --> RUN
    M --> RUN
    RUN --> REG[Registry version]
```

`debt_to_income` and `history_to_age` are derived deterministically. Employment is encoded with a
fixed sorted vocabulary. Region is retained for monitoring and gate evaluation but excluded from
the scoring matrix. The saved feature artifact records transformations and its source dataset.

## Model lifecycle

```mermaid
stateDiagram-v2
    [*] --> Candidate: training succeeds
    Candidate --> Staging: all automated gates pass
    Candidate --> Archived: any gate fails
    Staging --> Production: explicit approval
    Staging --> Archived: rejected / expired
    Production --> Archived: superseded
    Archived --> Staging: rollback requested
    Staging --> Production: rollback approved
```

Database constraints reject unknown states, application transition rules reject invalid edges, and
every transition records actor, decision, reason, previous state, next state, and timestamp.

