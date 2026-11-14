import io
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from rul_utils import (COLUMNS, attach_official_rul, last_cycle_rows,
                       load_cmapps, metrics, nasa_score, predict_df, shifted_sensor, drift_stats)


def test_workflow():
    rng = np.random.default_rng(42)
    data = []
    for i in range(1, 4):
        for cyc in range(1, 6):
            data.append([i, cyc] + [0.1, 0.2, 0.3] + rng.normal(size=21).tolist())
    df = pd.DataFrame(data, columns=COLUMNS)
    text = df.to_csv(sep=" ", header=False, index=False)
    raw = io.BytesIO(text.encode()); raw.name = "test_FD001.txt"
    frame = load_cmapps(raw)
    assert frame.shape == (15, 26)
    features = ['sensor_4', 'sensor_9', 'sensor_11']
    model = RandomForestRegressor(n_estimators=10, random_state=42).fit(frame[features], np.arange(len(frame)))
    pred = predict_df(model, features, frame)
    label_file = io.BytesIO(b"9\n7\n5\n")
    with_real = attach_official_rul(pred, label_file)
    final = last_cycle_rows(with_real)
    assert len(final) == 3
    assert list(final.RUL_real) == [9, 7, 5]
    assert metrics(final.RUL_real, final.RUL_predicho)['RMSE'] >= 0
    assert nasa_score(final.RUL_real, final.RUL_predicho) >= 0
    changed, delta = shifted_sensor(frame, 'sensor_9', 0.5, frame)
    assert delta > 0
    assert drift_stats(frame.sensor_9, changed.sensor_9)['KS'] >= 0

if __name__ == '__main__':
    test_workflow()
    print('PRUEBAS CORRECTAS')
