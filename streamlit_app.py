# streamlit_app.py
import streamlit as st
import numpy as np
import pandas as pd
import os
import random
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

# ----------------------------------------
# 1. 모델 로드 (가장 최근 .keras 파일)
# ----------------------------------------
MODEL_DIR = "saved_models"

def get_latest_model():
    models = [f for f in os.listdir(MODEL_DIR) if f.endswith(".keras")]
    if not models:
        return None
    models.sort(reverse=True)  # 최신 모델이 위에 오도록 정렬
    return os.path.join(MODEL_DIR, models[0])

latest_model_path = get_latest_model()
model = load_model(latest_model_path) if latest_model_path else None

# ----------------------------------------
# 2. 데이터 로딩 및 스케일링 학습
# ----------------------------------------
data = load_iris()
X = data.data
y = data.target
feature_names = data.feature_names
target_names = data.target_names  # ['setosa', 'versicolor', 'virginica']

scaler = StandardScaler()
scaler.fit(X)

# ----------------------------------------
# 3. Streamlit UI
# ----------------------------------------
st.title("Iris 품종 분류기 (Iris Species Predictor)")

if model:
    st.markdown(f"불러온 모델: `{os.path.basename(latest_model_path)}`")
else:
    st.error("저장된 모델을 찾을 수 없습니다. 학습을 먼저 진행하세요.")

# ----------------------------------------
# 4. 입력: 랜덤 샘플 선택 및 입력값 표시
# ----------------------------------------
st.sidebar.header("입력값 설정")

# 초기값 설정
if "random_sample" not in st.session_state:
    st.session_state.random_sample = X[random.randint(0, X.shape[0] - 1)]

# 샘플 무작위 선택 버튼
if st.sidebar.button("샘플 랜덤 선택"):
    st.session_state.random_sample = X[random.randint(0, X.shape[0] - 1)]

# 현재 샘플 입력값 표시
user_input = []
for i, feature in enumerate(feature_names):
    val = st.sidebar.number_input(
        label=feature,
        min_value=float(X[:, i].min()),
        max_value=float(X[:, i].max()),
        value=float(st.session_state.random_sample[i]),
        format="%.2f",
        key=f"feature_{i}"
    )
    user_input.append(val)

# ----------------------------------------
# 5. 예측 수행
# ----------------------------------------
user_array = np.array(user_input).reshape(1, -1)
scaled_input = scaler.transform(user_array)

if st.button("예측 실행") and model:
    pred_probs = model.predict(scaled_input)[0]
    pred_class = np.argmax(pred_probs)
    pred_label = target_names[pred_class]

    st.subheader("예측 결과")
    st.write(f"예측된 품종: **{pred_label}**")
    st.write("품종별 예측 확률:")
    for i, name in enumerate(target_names):
        st.write(f"- {name}: {pred_probs[i]*100:.2f}%")

    st.success(f"이 샘플은 `{pred_label}` 품종으로 예측됩니다.")
