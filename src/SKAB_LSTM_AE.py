# SKAB_LSTM_AE.py
# ============================================================
# SKAB Dataset - LSTM Autoencoder (LSTM-AE)
#
# 실험 모드
# bUseAnomaly_free = True
#   - anomaly-free.csv 정상 데이터만 학습
#   - Valve 데이터 중 고정된 Test 파일로 검증
#
# bUseAnomaly_free = False
#   - Valve 데이터 중 80% 파일로 학습
#   - 동일한 Test 파일 20%로 검증
#
# 이상 점수
#   - 각 시퀀스의 마지막 시점에 대한 Reconstruction MSE
#   - 학습 데이터 Reconstruction Error의 상위 percentile을 threshold로 사용
#
# 주의
#   - CSV 파일별로 독립적으로 시퀀스를 생성합니다.
#   - 각 파일의 처음 SEQ_LEN - 1개 행은 예측/평가 대상에서 제외됩니다.
#   - y_true는 각 윈도우 마지막 시점의 anomaly label입니다.
# ============================================================

import os
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. 실험 및 하이퍼파라미터 설정
# ============================================================

# True  : 정상 데이터만 학습
# False : Valve 데이터 80% 파일로 학습
bUseAnomaly_free = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 데이터 폴더
DATA_DIR = os.path.join(BASE_DIR, "../data")

# 정상 학습 데이터
TRAIN_FILE = os.path.join(DATA_DIR, "anomaly-free","anomaly-free.csv")

print("BASE_DIR :", BASE_DIR)


RESULT_DIR = os.path.join(BASE_DIR, "results_lstm_ae")
os.makedirs(RESULT_DIR, exist_ok=True)

TEST_RATIO = 0.9
RANDOM_STATE = 42

# 시계열 윈도우 길이
SEQ_LEN = 60 #30

# LSTM-AE 설정
LSTM_UNITS = 64
DROPOUT = 0.1
EPOCHS = 50
BATCH_SIZE = 32 #128
LEARNING_RATE = 0.001

# 학습 Reconstruction Error의 상위 percentile을 이상 판정 기준으로 사용
THRESHOLD_PERCENTILE = 99.0

# 재현성
os.environ["PYTHONHASHSEED"] = str(RANDOM_STATE)
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.keras.utils.set_random_seed(RANDOM_STATE)


# ============================================================
# 2. 공통 함수
# ============================================================

EXCLUDE_COLUMNS = {
    "datetime",
    "timestamp",
    "time",
    "anomaly",
    "changepoint",
}


def get_feature_columns(df):
    """숫자형 센서 Feature만 반환하고 시간/정답 Label은 제외합니다."""
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    return [
        col for col in numeric_columns
        if col.lower() not in EXCLUDE_COLUMNS
    ]


def load_sensor_data(file_path, feature_columns, require_label=False):
    """
    CSV를 로드하고 공통 Feature 및 Label을 정리합니다.
    inf/NaN이 포함된 행은 제거합니다.
    """
    df = pd.read_csv(file_path, sep=";")

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"Feature 누락: {missing} / 파일: {file_path}"
        )

    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    if require_label:
        if "anomaly" not in df.columns:
            raise ValueError(f"anomaly 컬럼이 없습니다: {file_path}")

        y = pd.to_numeric(df["anomaly"], errors="coerce")
        valid_mask = X.notna().all(axis=1) & y.notna()

        X = X.loc[valid_mask].reset_index(drop=True)
        y = y.loc[valid_mask].reset_index(drop=True)
        y = (y.to_numpy() != 0).astype(np.int32)

        return X.to_numpy(dtype=np.float32), y

    X = X.dropna()
    return X.to_numpy(dtype=np.float32)


def make_windows(data, seq_len):
    """한 파일의 시계열에서 겹치는 슬라이딩 윈도우를 생성합니다."""
    if len(data) < seq_len:
        return np.empty((0, seq_len, data.shape[1]), dtype=np.float32)

    windows = np.stack(
        [data[i - seq_len:i] for i in range(seq_len, len(data) + 1)],
        axis=0,
    )
    return windows.astype(np.float32)


def make_labeled_windows(data, labels, seq_len):
    """
    입력 윈도우와 마지막 시점의 정답 Label을 생성합니다.
    반환되는 Label은 각 윈도우의 마지막 행에 해당합니다.
    """
    X_windows = make_windows(data, seq_len)
    if len(X_windows) == 0:
        return X_windows, np.empty((0,), dtype=np.int32)

    y_windows = np.asarray(
        [labels[i - 1] for i in range(seq_len, len(labels) + 1)],
        dtype=np.int32,
    )
    return X_windows, y_windows


def build_lstm_autoencoder(seq_len, n_features):
    """Sequence-to-sequence LSTM Autoencoder."""
    inputs = tf.keras.Input(shape=(seq_len, n_features), name="input_sequence")

    encoded = tf.keras.layers.LSTM(
        LSTM_UNITS,
        activation="tanh",
        return_sequences=False,
        name="encoder_lstm",
    )(inputs)
    encoded = tf.keras.layers.Dropout(DROPOUT)(encoded)

    repeated = tf.keras.layers.RepeatVector(seq_len, name="repeat_vector")(encoded)

    decoded = tf.keras.layers.LSTM(
        LSTM_UNITS,
        activation="tanh",
        return_sequences=True,
        name="decoder_lstm",
    )(repeated)

    outputs = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(n_features),
        name="reconstruction",
    )(decoded)

    model = tf.keras.Model(inputs, outputs, name="LSTM_Autoencoder")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
    )
    return model


def reconstruction_scores(model, windows):
    """
    각 윈도우의 마지막 시점에 대한 Feature 평균 제곱 오차를 계산합니다.
    반환값이 클수록 이상 가능성이 높습니다.
    """
    reconstructed = model.predict(
        windows,
        batch_size=BATCH_SIZE,
        verbose=0,
    )
    last_true = windows[:, -1, :]
    last_reconstructed = reconstructed[:, -1, :]

    scores = np.mean(
        np.square(last_true - last_reconstructed),
        axis=1,
    )
    return scores


# ============================================================
# 3. Valve CSV 파일 검색 및 고정 Train/Test 분할
# ============================================================

all_valve_files = []

for root, dirs, files in os.walk(DATA_DIR):
    dirs[:] = [
        d for d in dirs
        if d not in {"anomaly-free", "results", "results_lstm_ae"}
    ]

    for file in files:
        if file.lower().endswith(".csv"):
            file_path = os.path.join(root, file)
            # data 폴더 내부의 Valve CSV만 대상으로 합니다.
            all_valve_files.append(file_path)

all_valve_files = sorted(set(all_valve_files))

if len(all_valve_files) < 2:
    raise ValueError(
        "Valve CSV 파일이 2개 미만입니다. data 폴더 구조를 확인하세요."
    )

shuffled_files = all_valve_files.copy()
random.Random(RANDOM_STATE).shuffle(shuffled_files)

split_index = int(len(shuffled_files) * (1.0 - TEST_RATIO))
split_index = min(max(split_index, 1), len(shuffled_files) - 1)

train_files = shuffled_files[:split_index]
test_files = shuffled_files[split_index:]

# 두 실험 모드에서 동일한 test_files를 사용합니다.
validation_files = sorted(test_files)

print("=" * 65)
print("SKAB - LSTM Autoencoder")
print("=" * 65)
print("bUseAnomaly_free :", bUseAnomaly_free)
print("전체 Valve 파일  :", len(all_valve_files))
print("Train 파일 수    :", len(train_files))
print("Test 파일 수     :", len(validation_files))
print("SEQ_LEN          :", SEQ_LEN)


# ============================================================
# 4. 모든 파일에서 공통 Feature 선정
# ============================================================

if not os.path.isfile(TRAIN_FILE):
    raise FileNotFoundError(f"정상 학습 파일이 없습니다: {TRAIN_FILE}")

normal_df = pd.read_csv(TRAIN_FILE, sep=";")
normal_features = set(get_feature_columns(normal_df))

valve_feature_sets = []
for file_path in all_valve_files:
    df = pd.read_csv(file_path, sep=";")
    if "anomaly" not in df.columns:
        continue
    valve_feature_sets.append(set(get_feature_columns(df)))

if not valve_feature_sets:
    raise ValueError("anomaly 컬럼이 있는 Valve CSV를 찾지 못했습니다.")

# 정상 파일과 Valve 파일 전체에 공통으로 존재하는 Feature를 사용합니다.
common_features = set.intersection(normal_features, *valve_feature_sets)
FEATURE_COLUMNS = sorted(common_features)

if not FEATURE_COLUMNS:
    raise ValueError(
        "정상 데이터와 Valve 데이터 사이에 공통 센서 Feature가 없습니다."
    )

print("\n[공통 Feature]")
for col in FEATURE_COLUMNS:
    print(" -", col)


# ============================================================
# 5. 학습 데이터 구성
# ============================================================

train_sequences_raw = []

if bUseAnomaly_free:
    print("\n[학습 방식] Normal Data Only")

    normal_data = load_sensor_data(
        TRAIN_FILE,
        FEATURE_COLUMNS,
        require_label=False,
    )

    normal_windows = make_windows(normal_data, SEQ_LEN)
    if len(normal_windows) == 0:
        raise ValueError(
            f"정상 학습 데이터가 SEQ_LEN({SEQ_LEN})보다 짧습니다."
        )

    train_sequences_raw.append(normal_windows)

else:
    print("\n[학습 방식] Valve Data 80:20")

    for file_path in train_files:
        try:
            X_file, _ = load_sensor_data(
                file_path,
                FEATURE_COLUMNS,
                require_label=True,
            )
        except Exception as exc:
            print("[학습 파일 제외]", os.path.basename(file_path), exc)
            continue

        windows = make_windows(X_file, SEQ_LEN)
        if len(windows) > 0:
            train_sequences_raw.append(windows)

    if not train_sequences_raw:
        raise ValueError("학습 가능한 Valve 시퀀스가 없습니다.")

# 파일별 윈도우를 합칩니다. 파일 경계를 넘어 윈도우를 만들지 않습니다.
X_train_raw = np.concatenate(train_sequences_raw, axis=0)

if len(X_train_raw) == 0:
    raise ValueError("유효한 학습 윈도우가 없습니다.")

n_features = len(FEATURE_COLUMNS)

print("\n[학습 데이터]")
print("학습 윈도우 수 :", len(X_train_raw))
print("시퀀스 길이    :", SEQ_LEN)
print("Feature 수     :", n_features)


# ============================================================
# 6. 학습 데이터 기준 Scaling
# ============================================================

scaler = StandardScaler()

# 윈도우의 모든 시점으로 scaler를 학습합니다.
scaler.fit(X_train_raw.reshape(-1, n_features))

X_train_scaled = scaler.transform(
    X_train_raw.reshape(-1, n_features)
).reshape(-1, SEQ_LEN, n_features).astype(np.float32)


# ============================================================
# 7. LSTM-AE 학습
# ============================================================

print("\n" + "=" * 65)
print("LSTM Autoencoder 학습")
print("=" * 65)

model = build_lstm_autoencoder(SEQ_LEN, n_features)
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    ),
]

# 시퀀스 윈도우 단위로 무작위 분할합니다.
# Test 파일은 모델 학습/threshold 결정에 사용하지 않습니다.
history = model.fit(
    X_train_scaled,
    X_train_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1 if len(X_train_scaled) >= 20 else 0.0,
    shuffle=True,
    callbacks=callbacks if len(X_train_scaled) >= 20 else [],
    verbose=1,
)

print("\n모델 학습 완료")


# ============================================================
# 8. 학습 데이터 Reconstruction Error로 Threshold 결정
# ============================================================

train_scores = reconstruction_scores(model, X_train_scaled)

threshold = float(
    np.percentile(train_scores, THRESHOLD_PERCENTILE)
)

print("\n[이상 판정 Threshold]")
print("Threshold percentile :", THRESHOLD_PERCENTILE)
print("Reconstruction error :", threshold)


# ============================================================
# 9. 동일한 Test 데이터 평가
# ============================================================

all_y_true = []
all_y_pred = []
all_scores = []

file_results = []
prediction_results = []

print("\n" + "=" * 65)
print("Test 데이터 검증")
print("=" * 65)

for file_path in validation_files:
    file_name = os.path.relpath(file_path, DATA_DIR)

    try:
        X_file, y_file = load_sensor_data(
            file_path,
            FEATURE_COLUMNS,
            require_label=True,
        )
    except Exception as exc:
        print("[검증 파일 제외]", file_name, exc)
        continue

    X_windows_raw, y_true_file = make_labeled_windows(
        X_file,
        y_file,
        SEQ_LEN,
    )

    if len(X_windows_raw) == 0:
        print("[검증 파일 제외] 데이터 길이가 SEQ_LEN보다 짧음:", file_name)
        continue

    X_windows_scaled = scaler.transform(
        X_windows_raw.reshape(-1, n_features)
    ).reshape(-1, SEQ_LEN, n_features).astype(np.float32)

    scores_file = reconstruction_scores(
        model,
        X_windows_scaled,
    )

    y_pred_file = (scores_file > threshold).astype(np.int32)

    all_y_true.extend(y_true_file.tolist())
    all_y_pred.extend(y_pred_file.tolist())
    all_scores.extend(scores_file.tolist())

    precision = precision_score(
        y_true_file, y_pred_file, zero_division=0
    )
    recall = recall_score(
        y_true_file, y_pred_file, zero_division=0
    )
    f1 = f1_score(
        y_true_file, y_pred_file, zero_division=0
    )

    file_results.append({
        "File": file_name,
        "Samples": len(y_true_file),
        "Actual Anomaly": int(y_true_file.sum()),
        "Predicted Anomaly": int(y_pred_file.sum()),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Mean Reconstruction Error": float(np.mean(scores_file)),
    })

    prediction_results.append(
        pd.DataFrame({
            "File": file_name,
            "Time_Index": np.arange(SEQ_LEN - 1, len(X_file)),
            "Actual": y_true_file,
            "Predicted": y_pred_file,
            "Reconstruction_Error": scores_file,
            "Threshold": threshold,
        })
    )

    print("\n검증 파일:", file_name)
    print("데이터 수 :", len(y_true_file))
    print("실제 이상 :", int(y_true_file.sum()))
    print("예측 이상 :", int(y_pred_file.sum()))
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")


# ============================================================
# 10. 전체 성능 평가
# ============================================================

y_true = np.asarray(all_y_true, dtype=np.int32)
y_pred = np.asarray(all_y_pred, dtype=np.int32)
scores = np.asarray(all_scores, dtype=np.float64)

if len(y_true) == 0:
    raise ValueError("평가 가능한 Test 데이터가 없습니다.")

print("\n" + "=" * 65)
print("전체 Test 성능")
print("=" * 65)

print(f"\n[Classification Report] {bUseAnomaly_free}")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Anomaly"],
    zero_division=0,
))

precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)


print("[주요 성능 지표]")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")


roc_auc = None
pr_auc = None

if len(np.unique(y_true)) == 2:
    roc_auc = roc_auc_score(y_true, scores)
    pr_auc = average_precision_score(y_true, scores)
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")
else:
    print("ROC-AUC / PR-AUC 계산 불가: Test 정답에 한 클래스만 존재합니다.")


# ============================================================
# 11. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Anomaly"],
    yticklabels=["Normal", "Anomaly"],
)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("LSTM-AE - Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix.png"), dpi=150)
plt.show()
plt.close()


# ============================================================
# 12. ROC Curve
# ============================================================

if len(np.unique(y_true)) == 2:
    fpr, tpr, _ = roc_curve(y_true, scores)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("LSTM-AE - ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "roc_curve.png"), dpi=150)
    plt.show()
    plt.close()


# ============================================================
# 13. Precision-Recall Curve
# ============================================================

if len(np.unique(y_true)) == 2:
    precision_values, recall_values, _ = precision_recall_curve(
        y_true, scores
    )

    plt.figure(figsize=(7, 5))
    plt.plot(
        recall_values,
        precision_values,
        label=f"PR-AUC = {pr_auc:.4f}",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("LSTM-AE - Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "pr_curve.png"), dpi=150)
    plt.show()
    plt.close()


# ============================================================
# 14. Reconstruction Error 그래프
# ============================================================

plt.figure(figsize=(16, 4))
plt.plot(scores, linewidth=0.8, label="Reconstruction Error")
plt.axhline(
    threshold,
    linestyle="--",
    linewidth=1.2,
    label=f"Threshold = {threshold:.6f}",
)
plt.xlabel("Test Window Index")
plt.ylabel("Reconstruction Error")
plt.title("LSTM-AE - Reconstruction Error")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(RESULT_DIR, "reconstruction_error.png"),
    dpi=150,
)
plt.show()
plt.close()


# ============================================================
# 15. 실제 Label vs 예측 Label
# ============================================================

plt.figure(figsize=(16, 4))
plt.plot(
    y_true,
    marker="o",
    markersize=2,
    linewidth=0.8,
    label="True",
)
plt.plot(
    y_pred,
    marker="x",
    markersize=2,
    linewidth=0.8,
    label="Predicted",
)
plt.title("LSTM-AE - Anomaly Detection")
plt.xlabel("Test Window Index")
plt.ylabel("Anomaly")
plt.yticks([0, 1])
plt.ylim(-0.1, 1.1)
plt.legend(loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(RESULT_DIR, "anomaly_detection.png"),
    dpi=150,
)
plt.show()
plt.close()


# ============================================================
# 16. 결과 저장
# ============================================================

result_df = pd.DataFrame(file_results)
result_df.to_csv(
    os.path.join(RESULT_DIR, "file_results.csv"),
    index=False,
    encoding="utf-8-sig",
)

if prediction_results:
    prediction_df = pd.concat(prediction_results, ignore_index=True)
    prediction_df.to_csv(
        os.path.join(RESULT_DIR, "predictions.csv"),
        index=False,
        encoding="utf-8-sig",
    )

history_df = pd.DataFrame(history.history)
history_df.to_csv(
    os.path.join(RESULT_DIR, "training_history.csv"),
    index=False,
    encoding="utf-8-sig",
)

model.save(os.path.join(RESULT_DIR, "lstm_autoencoder.keras"))

print("\n" + "=" * 65)
print("LSTM-AE 평가 완료")
print("=" * 65)
print("학습 모드 :", "Anomaly-free Only" if bUseAnomaly_free else "Valve 80:20")
print("학습 윈도우 수 :", len(X_train_scaled))
print("검증 윈도우 수 :", len(y_true))
print("Threshold :", threshold)
print("결과 폴더 :", RESULT_DIR)
