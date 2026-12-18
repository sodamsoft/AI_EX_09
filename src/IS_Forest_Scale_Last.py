
# IS_Forest_2.py
# ============================================================
# SKAB Dataset - Isolation Forest
#
# 실험 모드
#
# bUseAnomaly_free = True
#   - anomaly-free.csv 정상 데이터만 학습
#   - Valve 데이터 전체 검증
#
# bUseAnomaly_free = False
#   - Valve 데이터 80% 학습
#   - Valve 데이터 20% 검증
#
# 평가 지표
#   - Precision
#   - Recall
#   - F1-score
#   - ROC-AUC
#   - PR-AUC
#
# 결과
#   - Confusion Matrix
#   - ROC Curve
#   - PR Curve
#   - 파일별 성능
#   - 전체 예측 결과
# ============================================================

import os
import glob
import warnings
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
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


# True  : 정상 데이터만 학습
# False : Valve 데이터 80:20 학습/검증
bUseAnomaly_free = True



# ============================================================
# 1. 환경 설정
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 데이터 폴더
DATA_DIR = os.path.join(BASE_DIR, "../data")

# 정상 학습 데이터
TRAIN_FILE = os.path.join(DATA_DIR, "anomaly-free","anomaly-free.csv")

print("BASE_DIR :", BASE_DIR)

TEST_RATIO = 0.2


# Isolation Forest 설정
N_ESTIMATORS = 200

CONTAMINATION = "auto"

RANDOM_STATE = 42

# 결과 저장 폴더
RESULT_DIR = os.path.join(BASE_DIR, "../results")

os.makedirs(RESULT_DIR, exist_ok=True)



# ============================================================
# Valve CSV 파일 검색
# ============================================================

all_valve_files = []

for root, dirs, files in os.walk(DATA_DIR):

    # 결과 폴더 및 정상 데이터 폴더 제외
    dirs[:] = [
        d for d in dirs
        if d not in ["anomaly-free", "results"]
    ]

    for file in files:
        if file.endswith(".csv"):
            all_valve_files.append(
                os.path.join(root, file)
            )

all_valve_files = sorted(all_valve_files)


# ============================================================
# Train / Test 파일 분할
# ============================================================

random.seed(RANDOM_STATE)

shuffled_files = all_valve_files.copy()
random.shuffle(shuffled_files)

split_index = int(len(shuffled_files) * (1 - TEST_RATIO))

train_files = shuffled_files[:split_index]
test_files = shuffled_files[split_index:]




# ============================================================
# 2. Feature 설정
# ============================================================

EXCLUDE_COLUMNS = [
    "datetime",
    "timestamp",
    "time",
    "anomaly",
    "changepoint",
]


def get_feature_columns(df):

    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    feature_columns = [
        col for col in numeric_columns
        if col.lower() not in EXCLUDE_COLUMNS
    ]

    return feature_columns


# ============================================================
# 3. CSV 파일 검색
# ============================================================
'''
all_csv_files = glob.glob(
    os.path.join(
        DATA_DIR,
        "**",
        "*.csv"
    ),
    recursive=True
)

# anomaly-free 및 results 폴더 제외
valve_files = []

for file_path in all_csv_files:
    relative_path = os.path.relpath(file_path, DATA_DIR)
    path_parts = relative_path.split(os.sep)

    # 정상 학습 폴더 제외
    if "anomaly-free" in path_parts:
        continue

    # 결과 저장 폴더 제외
    if "results" in path_parts:
        continue

    valve_files.append(file_path)


valve_files = sorted(valve_files)

if not valve_files:
    raise FileNotFoundError(
        "Valve CSV 파일을 찾을 수 없습니다."
    )


print("=" * 60)
print("SKAB - Isolation Forest")
print("=" * 60)

print("\n[실험 설정]")

print(
    "bUseAnomaly_free:",
    bUseAnomaly_free
)

print(
    "Valve 파일 수:",
    len(valve_files)
)
'''


# ============================================================
# 4. 학습 / 검증 데이터 구성
# ============================================================

if bUseAnomaly_free:
    # --------------------------------------------------------
    # Case A : 정상 데이터만 학습
    # --------------------------------------------------------
    print("\n[학습 방식]")
    print("Normal Data Only")

    if not os.path.isfile(TRAIN_FILE):
        raise FileNotFoundError(f"학습 파일이 없습니다: {TRAIN_FILE}")

    train_df = pd.read_csv(TRAIN_FILE, sep=";")

    FEATURE_COLUMNS = get_feature_columns(train_df)

    if not FEATURE_COLUMNS:
        raise ValueError("사용 가능한 Feature가 없습니다.")

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_train = X_train.dropna()

    # Valve 전체를 검증에 사용
    #validation_files = valve_files
    validation_files = test_files
else:

    # --------------------------------------------------------
    # Case B : Valve 데이터 80:20 학습 / 검증
    # --------------------------------------------------------

    print("\n[학습 방식]")
    print("Valve Data 80:20")

    '''
    if len(valve_files) < 2:
        raise ValueError("80:20 분할을 위해 최소 2개의 Valve CSV가 필요합니다.")


    train_files, validation_files = train_test_split(
        valve_files,
        test_size=0.2,
        random_state=RANDOM_STATE,
        shuffle=True
    )
    '''
    validation_files = test_files

    print("\n학습 파일 수:", len(train_files))
    print("검증 파일 수:", len(validation_files))

    # --------------------------------------------------------
    # 학습 파일 로드
    # --------------------------------------------------------

    train_data = []

    for file_path in train_files:

        df = pd.read_csv(file_path, sep=";")

        if "anomaly" not in df.columns:
            print("[제외] anomaly 컬럼 없음:", file_path)
            continue

        columns = get_feature_columns(df)

        if not columns:
            continue

        train_data.append(df[columns].copy())

    if not train_data:
        raise ValueError("학습 가능한 Valve 데이터가 없습니다.")

    # --------------------------------------------------------
    # 공통 Feature 선정
    # --------------------------------------------------------

    FEATURE_COLUMNS = sorted(
        set.intersection(
            *[
                set(df.columns)
                for df in train_data
            ]
        )
    )

    if not FEATURE_COLUMNS:

        raise ValueError(
            "공통 Feature가 없습니다."
        )

    # --------------------------------------------------------
    # 학습 데이터 통합
    # --------------------------------------------------------

    X_train = pd.concat(
        [
            df[FEATURE_COLUMNS]
            for df in train_data
        ],
        ignore_index=True
    )

    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_train = X_train.dropna()


# ============================================================
# 5. 학습 데이터 확인
# ============================================================

if len(X_train) == 0:

    raise ValueError(
        "유효한 학습 데이터가 없습니다."
    )


print("\n" + "=" * 60)
print("학습 데이터 정보")
print("=" * 60)

print(
    "학습 데이터 수:",
    len(X_train)
)

print(
    "Feature 수:",
    len(FEATURE_COLUMNS)
)

print("\n[Feature 목록]")

for col in FEATURE_COLUMNS:

    print(" -", col)


print("\n[학습 데이터 통계]")

print(
    X_train.describe()
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# ============================================================
# 6. Isolation Forest 학습
# ============================================================

print("\n" + "=" * 60)
print("Isolation Forest 학습")
print("=" * 60)

model = IsolationForest(

    n_estimators=N_ESTIMATORS,

    contamination=CONTAMINATION,

    random_state=RANDOM_STATE,

    n_jobs=-1

)

model.fit(X_train_scaled)

print("\n모델 학습 완료")


# ============================================================
# 7. 검증 데이터 평가
# ============================================================

all_y_true = []
all_y_pred = []
all_scores = []

file_results = []
prediction_results = []


print("\n" + "=" * 60)
print("검증 시작")
print("=" * 60)


for file_path in sorted(validation_files):

    # --------------------------------------------------------
    # 데이터 로드
    # --------------------------------------------------------

    df = pd.read_csv(
        file_path,
        sep=";"
    )

    file_name = os.path.relpath(
        file_path,
        DATA_DIR
    )

    if "anomaly" not in df.columns:

        print(
            "\n[제외] anomaly 컬럼 없음:",
            file_name
        )

        continue

    # Feature 누락 확인
    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:

        print(
            "\n[제외] Feature 누락:",
            file_name,
            missing_columns
        )

        continue

    # --------------------------------------------------------
    # 입력 데이터 구성
    # --------------------------------------------------------

    X = df[
        FEATURE_COLUMNS
    ].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # 정답 Label
    y = pd.to_numeric(
        df["anomaly"],
        errors="coerce"
    )

    # 유효 데이터
    valid_mask = (
        X.notna().all(axis=1)
        &
        y.notna()
    )

    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    if len(X) == 0:
        continue

    # SKAB Label
    # 0 : Normal
    # 1 : Anomaly
    y_true = (
        y.to_numpy() != 0
    ).astype(int)

    # --------------------------------------------------------
    # 이상 탐지
    # --------------------------------------------------------

    # predict()
    #  1 : Normal
    # -1 : Anomaly

    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)

    y_pred = (
        pred == -1
    ).astype(int)

    # decision_function()
    # 값이 작을수록 이상치
    decision_scores = model.decision_function(X_scaled)

    # 이상 점수는 클수록 이상
    anomaly_scores = -decision_scores

    # --------------------------------------------------------
    # 결과 누적
    # --------------------------------------------------------

    all_y_true.extend(
        y_true
    )

    all_y_pred.extend(
        y_pred
    )

    all_scores.extend(
        anomaly_scores
    )

    # --------------------------------------------------------
    # 파일별 성능
    # --------------------------------------------------------

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    file_results.append({

        "File": file_name,

        "Samples": len(y_true),

        "Actual Anomaly": int(
            y_true.sum()
        ),

        "Predicted Anomaly": int(
            y_pred.sum()
        ),

        "Precision": precision,

        "Recall": recall,

        "F1-score": f1

    })

    # --------------------------------------------------------
    # 예측 결과 저장용
    # --------------------------------------------------------

    result_part = pd.DataFrame({

        "File": file_name,

        "Actual": y_true,

        "Predicted": y_pred,

        "Anomaly_Score": anomaly_scores

    })

    prediction_results.append(
        result_part
    )

    # --------------------------------------------------------
    # 출력
    # --------------------------------------------------------

    print("\n검증 파일:", file_name)

    print(
        "데이터 수:",
        len(y_true)
    )

    print(
        "실제 이상:",
        int(y_true.sum())
    )

    print(
        "예측 이상:",
        int(y_pred.sum())
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall:    {recall:.4f}"
    )

    print(
        f"F1-score:  {f1:.4f}"
    )


# ============================================================
# 8. 전체 성능 평가
# ============================================================

y_true = np.asarray(
    all_y_true
)

y_pred = np.asarray(
    all_y_pred
)

scores = np.asarray(
    all_scores
)

if len(y_true) == 0:

    raise ValueError(
        "평가 가능한 검증 데이터가 없습니다."
    )


print("\n" + "=" * 60)
print("전체 검증 성능")
print("=" * 60)


# ------------------------------------------------------------
# Classification Report
# ------------------------------------------------------------

print("\n[Classification Report]")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Normal",
            "Anomaly"
        ],
        zero_division=0
    )
)


# ------------------------------------------------------------
# 주요 성능 지표
# ------------------------------------------------------------
precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

print("\n[주요 성능 지표]")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")



# ROC-AUC 및 PR-AUC
if len(np.unique(y_true)) == 2:
    roc_auc = roc_auc_score(
        y_true,
        scores
    )

    pr_auc = average_precision_score(
        y_true,
        scores
    )

    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}" )

else:
    print("ROC-AUC / PR-AUC 계산 불가")


# ============================================================
# 9. Confusion Matrix
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Normal",
        "Anomaly"
    ],
    yticklabels=[
        "Normal",
        "Anomaly"
    ]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.title(
    "Isolation Forest - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "confusion_matrix.png"
    ),
    dpi=150
)

plt.show()


# ============================================================
# 10. ROC Curve
# ============================================================

if len(np.unique(y_true)) == 2:

    fpr, tpr, thresholds = roc_curve(
        y_true,
        scores
    )

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")

    plt.legend()

    plt.grid()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULT_DIR,
            "roc_curve.png"
        ),
        dpi=150
    )

    plt.show()


# ============================================================
# 11. Precision-Recall Curve
# ============================================================

if len(np.unique(y_true)) == 2:
    precision_values, recall_values, thresholds = (
        precision_recall_curve(
            y_true,
            scores
        )
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall_values,
        precision_values,
        label=f"PR-AUC = {pr_auc:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            RESULT_DIR,
            "pr_curve.png"
        ),
        dpi=150
    )

    plt.show()


# ============================================================
# 12. 파일별 성능 저장
# ============================================================

result_df = pd.DataFrame(
    file_results
)

result_df.to_csv(

    os.path.join(
        RESULT_DIR,
        "file_results.csv"
    ),

    index=False,

    encoding="utf-8-sig"

)

print("\n[파일별 성능]")

print(
    result_df.to_string(
        index=False
    )
)


# ============================================================
# 13. 전체 예측 결과 저장
# ============================================================

if prediction_results:

    prediction_df = pd.concat(
        prediction_results,
        ignore_index=True
    )

    prediction_df.to_csv(

        os.path.join(
            RESULT_DIR,
            "predictions.csv"
        ),

        index=False,

        encoding="utf-8-sig"

    )


# ============================================================
# 14. 최종 결과
# ============================================================

print("\n" + "=" * 60)

print("Isolation Forest 평가 완료")

print("=" * 60)

print(
    "학습 모드:",
    "Anomaly_free Only" if bUseAnomaly_free else "Valve 80:20"
)

print(
    "학습 데이터:",
    len(X_train)
)

print(
    "검증 데이터:",
    len(y_true)
)

print(
    "결과 폴더:",
    RESULT_DIR
)



# ============================================================
# 실제 Label vs 예측 Label 시각화
# ============================================================

plt.figure(figsize=(16, 4))

plt.plot(
    y_true,
    marker="o",
    markersize=3,
    linewidth=1,
    label="True"
)

plt.plot(
    y_pred,
    marker="x",
    markersize=4,
    linewidth=1,
    label="Predicted"
)

plt.title("Anomaly Detection")

plt.xlabel("Time Index")
plt.ylabel("Anomaly")

plt.yticks([0, 1])
plt.ylim(-0.1, 1.1)

plt.legend(loc="upper left")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "anomaly_detection.png"
    ),
    dpi=150
)

plt.show()
plt.close()