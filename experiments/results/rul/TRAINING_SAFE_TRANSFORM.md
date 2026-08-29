# Training-safe transform usage (STEP 5)

Do **not** fit one global scaler on all bearings and reuse it for CV.

```python
from src.rul.splits import leave_one_bearing_out, filter_bearings
from src.rul.scaling import BearingFeatureScaler
from src.rul.health_indicator import fit_health_indicators, transform_health_indicators
from src.rul.rul_target import attach_rul_to_dataset

df = attach_rul_to_dataset(raw_feature_df)
for fold in leave_one_bearing_out():
    train = filter_bearings(df, fold.train_bearings)
    test = filter_bearings(df, [fold.held_out_bearing])
    scaler = BearingFeatureScaler(feature_columns=selected, method='robust')
    scaler.fit(train, train_bearings=fold.train_bearings)
    train_x = scaler.transform(train)
    test_x = scaler.transform(test)
    # HI (optional):
    state = fit_health_indicators(df, fold.train_bearings, selected)
    train_hi = transform_health_indicators(train, state)
    test_hi = transform_health_indicators(test, state)
```

RUL columns are targets only. Never use `N` as an input feature.
