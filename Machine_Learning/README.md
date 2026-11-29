# 머신러닝 (506209-02) 실습 정리
 
데이터 전처리부터 회귀, 분류, 앙상블, 비지도학습, 인공신경망(DNN/CNN), 하이퍼파라미터 최적화까지 다루었습니다.

---

##  사용 기술 및 라이브러리
- **Language:** Python 3
- **Data & Visualization:** `NumPy`, `Pandas`, `Matplotlib`
- **Machine Learning & Optimization:** `Scikit-learn`, `XGBoost`, `Scikit-optimize (skopt)`
- **Deep Learning:** `TensorFlow / Keras`

---

##  주차별 실습 내용 요약

### Week 02: 데이터 전처리 및 첫 머신러닝 모델 구축
- **결측치 처리:** `SimpleImputer(strategy='mean')`를 활용해 수치형 결측 데이터를 평균값으로 대체
- **데이터 스케일링 비교:** 이상치가 포함된 데이터에서 `MinMaxScaler`(0~1 정규화, 이상치로 인한 정상 데이터 압축 현상 확인)와 `StandardScaler`(평균 0, 분산 1 표준화)의 변환 차이 비교
- **범주형 데이터 인코딩:** `LabelEncoder`(정수 매핑 시 순서 왜곡 주의점 확인) 및 `pd.get_dummies()`를 활용한 원-핫 인코딩(One-Hot Encoding)
- **KNN 분류 기초:** 붓꽃(`load_iris`) 데이터를 `train_test_split`(8:2)로 분할하고 `KNeighborsClassifier(n_neighbors=3)`로 품종 분류 및 정확도 평가

### Week 03: 경사하강법(Gradient Descent) 구현 및 비교
- **단순 선형 회귀 (Batch GD):** 전체 데이터를 사용해 MSE 손실 함수의 기울기를 계산하고 파라미터($w, b$)를 업데이트하는 과정 직접 구현
- **학습률(Learning Rate) 실험:** 동일 데이터에 학습률 `1.5`(발산/Overshooting), `0.1`(안정적 수렴), `0.001`(수렴 지연)을 각각 적용하여 손실 변화 비교
- **다중 선형 회귀:** 2개 특성 데이터($y = 3x_1 + 5x_2 + 2$)에서 행렬 내적(`X.T.dot(error)`)을 활용해 다중 가중치를 동시 업데이트
- **경사하강법 변형 비교:** 매 에포크 데이터 셔플 후 1개 샘플씩 갱신하는 **SGD**와 배치 단위(`batch_size=32`)로 갱신하는 **Mini-Batch GD** 구현 및 수렴 안정성·속도 비교

### Week 04: 다항 회귀, 과적합과 정규화 (Ridge & Lasso)
- **다항 회귀와 과적합 확인:** 비선형 가상 주택 데이터에 10차 다항식(`PolynomialFeatures(degree=10)`)을 적용해 훈련 데이터에 과도하게 맞춰지는 과적합(Overfitting) 현상 시각화
- **가상 데이터 정규화 실험:** 10차 다항 회귀 모델에 **Ridge(L2)** 및 **Lasso(L1)** 규제를 적용하여 곡선 완만화 및 일반화 성능 개선 확인
- **실제 데이터(캘리포니아 주택 가격) 비교:** `fetch_california_housing` (20,640개 샘플, 8개 특성)에 표준화 후 Ridge(`alpha=1.0`, $R^2=0.5758$)와 Lasso(`alpha=0.1`, $R^2=0.4814$) 적용
  - **Ridge:** 모든 특성의 가중치를 유지하며 크기만 축소
  - **Lasso:** 불필요한 5개 특성의 가중치를 `0`으로 만들어 자동 특성 선택(Feature Selection) 수행

### Week 05: 분류 모델 성능 평가 지표
- **데이터 및 모델:** 위스콘신 유방암 진단 데이터셋(`load_breast_cancer`), `StandardScaler`, `LogisticRegression`
- **주요 실습:**
  - **혼동 행렬 및 분류 보고서:** TP/TN/FP/FN 도출 및 정밀도(Precision), 재현율(Recall), F1 점수 산출(악성 미탐지 최소화를 위한 재현율 중심 해석)
  - **PR 곡선 & ROC-AUC 평가:** 임계값(Threshold) 변화에 따른 트레이드오프 시각화, AUC(`0.9974`) 산출 및 Youden's J 통계 기반 최적 임계값(`0.6207`) 탐색

### Week 06: 결정 트리와 배깅 (Random Forest)
- **데이터 및 모델:** 유방암 진단 데이터셋, `DecisionTreeClassifier`, `RandomForestClassifier`
- **주요 실습:**
  - **결정 트리:** 깊이 제한 없는 트리의 과적합 확인 후 가지치기(`max_depth=5`, `min_samples_split=10`, `min_samples_leaf=5`) 적용, 텍스트 규칙(`export_text`) 및 상위 10개 특성 중요도 추출
  - **랜덤 포레스트:** 단일 트리 대비 성능·과적합 비교, `n_estimators`(1~500) 변화 실험, 5-Fold 교차 검증(`cross_val_score`) 및 특성 중요도 분포 비교

### Week 07: 부스팅과 스태킹 앙상블
- **데이터 및 모델: 유방암 진단 데이터셋, `AdaBoostClassifier`, `XGBClassifier` / `xgb.train`, `StackingClassifier`
- **주요 실습:**
  - **AdaBoost:** 깊이 1 결정 트리(Decision Stump) 순차 학습, `staged_score` 및 `learning_rate` 실험, 약한 학습기 가중치($\alpha$)·오류율($\epsilon$) 확인
  - **XGBoost:** `DMatrix` 변환, `early_stopping_rounds=20` 적용, L1/L2 정규화(`reg_alpha`, `reg_lambda`) 비교, 3가지 중요도(`weight`, `gain`, `cover`) 분석
  - **스태킹(Stacking):** Level 0 모델 5종(DT, RF, GB, SVM, KNN)과 Level 1 메타 모델(`LogisticRegression`) 결합 및 메타 모델 회귀 계수 분석

### Week 11: 비지도학습 — 군집화 및 차원 축소
- **데이터 및 모델:** `load_iris`, 비구형 데이터(`make_moons`, `make_circles`), `load_digits`, `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `PCA`
- **주요 실습:**
  - **K-Means:** 엘보우 기법(WCSS)과 실루엣 점수(Silhouette Score)로 최적 군집 수($K=3$) 탐색, 스케일링 유무 비교
  - **계층적 군집화:** 병합형(Agglomerative) 군집화, 덴드로그램 시각화, 4가지 연결 방식(`Ward`, `Complete`, `Average`, `Single`) 및 ARI 평가
  - **DBSCAN:** K-거리 그래프를 통한 `eps` 탐색, 핵심점·경계점·노이즈 탐지 및 비구형 데이터 분리 성능 비교
  - **PCA:** 4D Iris → 2D 축소, 설명 분산 비율 확인, Biplot 시각화, 차원 축소 후 K-Means 결합 및 고차원 Digits(64D) 축소 실험

### Week 12: 다층 인공신경망(DNN) 기초
- **데이터 및 모델:** 유방암 진단 데이터셋, Keras `Sequential` 모델(입력 30 → 은닉 16 ReLU → 은닉 8 ReLU → 출력 1 Sigmoid)
- **주요 실습:** `binary_crossentropy` 기반 이진 분류 모델 구축, 옵티마이저(`SGD` vs `Adam`)와 배치 크기(`16` vs `64`) 4가지 조합별 학습/검증 손실 및 정확도 수렴 곡선 비교

### Week 13: 1D / 2D 합성곱 신경망(CNN) 실습
- **Conv1D 기반 시계열 행동 분류:** 3축 가속도계 센서 데이터(`accelerometer_data_csv.csv`)에 슬라이딩 윈도우(`window_size=30`) 및 원-핫 인코딩을 적용해 4가지 행동(walking, sitting, upstair, downstair) 분류 (테스트 정확도 `0.9737`)
- **Conv2D 기반 이미지 분류:** `28x28x1` 정규화된 MNIST 데이터로 공간 특징 추출 및 10개 숫자 분류 (테스트 정확도 `0.9818`), `plot_model` 구조 시각화

### Week 14: 베이지안 최적화 (Bayesian Optimization)
- **데이터 및 모델:** 유방암 진단 데이터셋, `RandomForestClassifier`, `skopt.BayesSearchCV`
- **주요 실습:** 7개 하이퍼파라미터 탐색 공간 정의 후 F1 점수 기준 3-Fold 교차 검증으로 30회 반복 탐색 수행(테스트 정확도 `0.9649`, F1 Score `0.9722`) 및 반복별 최고 점수 수렴 과정 시각화
