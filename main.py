"""Воспроизводимый прогноз продаж: Horizon Adaptive Ensemble.

Запуск: python main.py
Валидация: python main.py --cutoff 2021-08 --output validation.csv
Дополнительный сабмит: python main.py --backup-output submission_adaptive_triple.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

SEED = 42
FINAL_CUTOFF = '2021-11'

def make_features(hist, cutoff, horizon):

    features = pd.DataFrame({
        'unit': train['unit'].astype(str).to_numpy(),
        'horizon': horizon
    })

    # Календарный месяц прогноза
    target_date = pd.Period(
        cutoff, freq='M'
    ) + horizon

    features['month'] = target_date.month

    # Лаговые признаки
    for lag in [1, 2, 3, 6, 12]:
        features[f'lag_{lag}'] = hist[:, -lag]

    # Статистики за разные периоды
    for window in [3, 6, 12]:

        values = hist[:, -window:]

        features[f'mean_{window}'] = values.mean(axis=1)

        features[f'median_{window}'] = np.median(
            values, axis=1
        )

        features[f'std_{window}'] = values.std(axis=1)

    # Доля нулевых продаж
    features['zero_share_12'] = (
        hist[:, -12:] == 0
    ).mean(axis=1)

    # Изменение уровня продаж
    features['trend'] = (
        hist[:, -3:].mean(axis=1)
        - hist[:, -6:-3].mean(axis=1)
    )

    # Продажи в аналогичном месяце прошлого года
    features['seasonal_lag'] = hist[
        :, -(13 - horizon)
    ]

    return features

def build_training_dataset(cutoff):

    cutoff_idx = month_cols.index(cutoff)

    values = train[month_cols].to_numpy(dtype=float)

    X_parts = []
    y_parts = []

    # Начинаем с 12 месяцев истории
    for origin in range(11, cutoff_idx):

        hist = values[:, :origin + 1]

        origin_month = month_cols[origin]

        for horizon in [1, 2, 3]:

            target_idx = origin + horizon

            # Защита от утечки данных
            if target_idx > cutoff_idx:
                continue

            X = make_features(
                hist,
                origin_month,
                horizon
            )

            y = values[:, target_idx]

            X_parts.append(X)
            y_parts.append(y)

    X_train = pd.concat(
        X_parts, ignore_index=True
    )

    y_train = np.concatenate(y_parts)

    return X_train, y_train

def catboost_forecast(model, hist, cutoff):

    predictions = []

    for horizon in [1, 2, 3]:

        X_pred = make_features(
            hist,
            cutoff,
            horizon
        )

        pred = model.predict(X_pred)

        predictions.append(pred)

    return np.column_stack(predictions)

#Ф-ция для обучения модели на всех cuttof

def train_catboost(cutoff):

    X, y = build_training_dataset(cutoff)

    cb_model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function='MAE',
        cat_features=['unit'],
        random_seed=SEED,
        task_type='CPU',
        thread_count=4,
        verbose=False,
        allow_writing_files=False
    )

    cb_model.fit(X, y)

    return cb_model

def get_scale(history):
    scale = np.abs(
        history[:, -12:]
    ).mean(axis=1)

    return np.maximum(scale, 1.0)

def make_normalized_features(history, cutoff, horizon):

    scale = get_scale(history)

    normalized_history = history / scale[:, None]

    X = make_features(
        normalized_history,
        cutoff=cutoff,
        horizon=horizon
    )

    X['log_scale'] = np.log1p(scale)

    return X

def build_normalized_training_dataset(cutoff):

    cutoff_idx = month_cols.index(cutoff)

    values = train[month_cols].to_numpy(dtype=float)

    X_parts = []
    y_parts = []
    weight_parts = []

    for origin_idx in range(11, cutoff_idx):

        current_history = values[:, :origin_idx + 1]

        current_cutoff = month_cols[origin_idx]

        scale = get_scale(current_history)

        for h in [1, 2, 3]:

            target_idx = origin_idx + h

            if target_idx > cutoff_idx:
                continue

            X = make_normalized_features(
                current_history,
                cutoff=current_cutoff,
                horizon=h
            )

            y = values[:, target_idx] / scale

            X_parts.append(X)
            y_parts.append(y)
            weight_parts.append(scale)

    X_train = pd.concat(
        X_parts,
        ignore_index=True
    )

    y_train = np.concatenate(y_parts)

    weights = np.concatenate(weight_parts)

    return X_train, y_train, weights

def predict_normalized(model, history, cutoff):

    scale = get_scale(history)

    predictions = []

    for h in [1, 2, 3]:

        X = make_normalized_features(
            history,
            cutoff=cutoff,
            horizon=h
        )

        pred_norm = model.predict(X)

        pred_original = pred_norm * scale

        predictions.append(pred_original)

    return np.column_stack(predictions)

def train_normalized_catboost(cutoff):

    X, y, weights = build_normalized_training_dataset(
        cutoff
    )

    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function='MAE',
        cat_features=['unit'],
        random_seed=SEED,
        task_type='CPU',
        thread_count=4,
        verbose=False,
        allow_writing_files=False
    )

    model.fit(
        X,
        y,
        sample_weight=weights
    )

    return model

def predict_lgb(model, history, cutoff):

    scale = np.maximum(
        np.abs(history[:, -12:]).mean(axis=1),
        1.0
    )

    predictions = []

    for h in [1, 2, 3]:

        X = make_normalized_features(
            history,
            cutoff,
            h
        )

        if isinstance(X, tuple):
            X = X[0]

        X = X.copy()

        X['unit'] = X['unit'].astype(
            unit_categories
        )

        X = X[model.feature_name_]

        pred_norm = model.predict(X)

        pred = pred_norm * scale

        predictions.append(pred)

    return np.column_stack(predictions)

horizon_best_weights = np.array([
    [0.2, 0.5, 0.3],
    [0.4, 0.0, 0.6],
    [0.3, 0.1, 0.6]
])

def predict_horizon_adaptive(p1, p2, p3, history):

    volumes = np.abs(history).sum(axis=1)
    top_indices = np.argsort(-volumes)[:20]

    prediction = np.zeros_like(p1, dtype=float)

    for h in range(3):

        w1, w2, w3 = horizon_best_weights[h]

        prediction[:, h] = (
            w1 * p1[:, h]
            + w2 * p2[:, h]
            + w3 * p3[:, h]
        )

        prediction[top_indices, h] = (
            0.2 * p1[top_indices, h]
            + 0.8 * p2[top_indices, h]
        )

    return prediction

def train_lightgbm(cutoff):
    """LightGBM на нормализованных признаках и взвешенной MAE."""
    X, y, weights = build_normalized_training_dataset(cutoff)
    X = X.copy()
    X['unit'] = X['unit'].astype(unit_categories)
    model = LGBMRegressor(
        objective='regression_l1',
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=20,
        reg_lambda=3.0,
        random_state=SEED,
        n_jobs=4,
        verbosity=-1
    )
    model.fit(X, y, sample_weight=weights, categorical_feature=['unit'])
    return model


def predict_adaptive_triple(p1, p2, p3, history):
    """Резервный ансамбль с едиными весами по горизонтам."""
    top_indices = np.argsort(-np.abs(history).sum(axis=1))[:20]
    prediction = 0.4 * p1 + 0.2 * p2 + 0.4 * p3
    prediction[top_indices] = 0.2 * p1[top_indices] + 0.8 * p2[top_indices]
    return prediction


def make_submission(prediction, future_months, reference_ids=None):
    """Формируем ID и проверяем корректность файла перед сохранением."""
    if prediction.shape != (len(train), 3) or not np.isfinite(prediction).all():
        raise ValueError('Некорректная форма или значения прогноза.')
    submission = pd.DataFrame({
        'id': [f'{sku}_{month}' for sku in train['sku'] for month in future_months],
        'prediction': prediction.flatten()
    })
    if not submission['id'].is_unique:
        raise ValueError('Обнаружены повторяющиеся ID.')
    if reference_ids is not None:
        if not reference_ids.is_unique or set(submission['id']) != set(reference_ids):
            raise ValueError('ID прогноза не совпадают с test.csv.')
        submission = submission.set_index('id').loc[reference_ids].reset_index()
    return submission


def calculate_metrics(history, actual, prediction):
    """Метрики по формулам официального evaluate_sku.py."""
    denominator = np.abs(actual).sum()
    if denominator == 0:
        raise ValueError('WAPE не определён: сумма модулей факта равна нулю.')
    wape = np.abs(actual - prediction).sum() / denominator
    scale = np.abs(history[:, 12:] - history[:, :-12]).mean(axis=1)
    valid = scale > 0
    mase = np.abs(actual - prediction).mean(axis=1)[valid] / scale[valid]
    print(f'WAPE: {wape:.4f}')
    print(f'Медиана MASE: {np.median(mase):.4f}')
    print(f'Доля SKU с MASE < 1: {(mase < 1).mean():.1%}')
    print(f'SKU в расчёте MASE: {valid.sum()} из {len(history)}')


def save_predictions(prediction, months, path, reference_ids):
    submission = make_submission(prediction, months, reference_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
    print(f'Сохранено: {path} | строк: {len(submission)}')
    print(f'Сумма прогнозов: {prediction.sum():.6f}')
    print(f'Минимум: {prediction.min():.6f}; максимум: {prediction.max():.6f}')
    print(f'Отрицательных прогнозов: {(prediction < 0).sum()}')
    print(submission.head(10).to_string(index=False))


def main():
    global train, month_cols, unit_categories

    parser = argparse.ArgumentParser(description='Horizon Adaptive Ensemble')
    parser.add_argument('--train', type=Path, default=Path('data/train.csv'))
    parser.add_argument('--test', type=Path, default=Path('data/test.csv'))
    parser.add_argument('--cutoff', default=FINAL_CUTOFF)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--backup-output', type=Path, default=None)
    args = parser.parse_args()
    is_final = args.cutoff == FINAL_CUTOFF
    output = args.output or Path('submission.csv' if is_final else 'validation.csv')
    if args.backup_output is not None and output.resolve() == args.backup_output.resolve():
        parser.error('Основной и резервный выходные файлы должны различаться.')
    np.random.seed(SEED)
    start = time.perf_counter()
    train = pd.read_csv(args.train)
    month_cols = sorted(col for col in train.columns if col.startswith('20'))
    if args.cutoff not in month_cols:
        parser.error('cutoff отсутствует в train.csv.')
    idx = month_cols.index(args.cutoff)
    if idx < 12:
        parser.error('Для обучения нужно минимум 13 месяцев истории.')
    if not is_final and len(month_cols) - idx - 1 < 3:
        parser.error('Для валидации нужно 3 месяца факта после cutoff.')
    if not train['sku'].is_unique:
        raise ValueError('SKU в train.csv должны быть уникальными.')
    unit_categories = pd.CategoricalDtype(categories=train['unit'].unique())
    history = train[month_cols[:idx + 1]].to_numpy(dtype=float)
    months = [str(pd.Period(args.cutoff, freq='M') + h) for h in [1, 2, 3]]
    reference_ids = pd.read_csv(args.test)['id'] if is_final else None
    print(f'Cutoff: {args.cutoff}; месяцы прогноза: {months}', flush=True)

    print('1/3: Обучение CatBoost V1', flush=True)
    model_v1 = train_catboost(args.cutoff)
    p1 = catboost_forecast(model_v1, history, args.cutoff)

    print('2/3: Обучение CatBoost V2', flush=True)
    model_v2 = train_normalized_catboost(args.cutoff)
    p2 = predict_normalized(model_v2, history, args.cutoff)

    print('3/3: Обучение LightGBM', flush=True)
    model_lgb = train_lightgbm(args.cutoff)
    p3 = predict_lgb(model_lgb, history, args.cutoff)

    prediction = predict_horizon_adaptive(p1, p2, p3, history)
    save_predictions(prediction, months, output, reference_ids)
    if not is_final:
        actual = train[months].to_numpy(dtype=float)
        calculate_metrics(history, actual, prediction)
    if args.backup_output is not None:
        backup = predict_adaptive_triple(p1, p2, p3, history)
        save_predictions(backup, months, args.backup_output, reference_ids)
        if not is_final:
            calculate_metrics(history, actual, backup)
    print(f'Общее время: {time.perf_counter() - start:.2f} сек.')


if __name__ == '__main__':
    main()
