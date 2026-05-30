import sys, warnings
warnings.filterwarnings("ignore")
import os; os.makedirs("models", exist_ok=True)

steps = []

try:
    from data_collection import fetch_stock_data
    df_raw = fetch_stock_data("AAPL")
    steps.append(f"[OK] Data fetched     : {len(df_raw)} rows | cols={list(df_raw.columns)}")
except Exception as e:
    steps.append(f"[FAIL] Data fetch: {e}"); print("\n".join(steps)); sys.exit(1)

try:
    from data_preprocessing import preprocess
    df_clean = preprocess(df_raw)
    steps.append(f"[OK] Preprocessed     : {len(df_clean)} rows")
except Exception as e:
    steps.append(f"[FAIL] Preprocess: {e}"); print("\n".join(steps)); sys.exit(1)

try:
    from feature_engineering import engineer_features
    df_feat = engineer_features(df_clean)
    rc = df_feat["Risk_Level"].value_counts().to_dict()
    steps.append(f"[OK] Feature rows     : {len(df_feat)} | Risk={rc}")
except Exception as e:
    steps.append(f"[FAIL] Features: {e}"); print("\n".join(steps)); sys.exit(1)

try:
    from model_training import train_classifier, train_regressor
    clf, le, metrics, fi, cm, _, _, _, classes = train_classifier(df_feat)
    reg, reg_metrics = train_regressor(df_feat)
    steps.append(f"[OK] Classifier       : Acc={metrics['Accuracy']:.2%}  F1={metrics['F1-Score']:.2%}")
    steps.append(f"[OK] Regressor        : MAE=${reg_metrics['MAE']}  RMSE=${reg_metrics['RMSE']}")
    steps.append(f"[OK] Top feature      : {fi.iloc[0]['Feature']} ({fi.iloc[0]['Importance']:.3f})")
except Exception as e:
    steps.append(f"[FAIL] Training: {e}"); print("\n".join(steps)); sys.exit(1)

try:
    from prediction import predict_current_risk, forecast_prices
    risk  = predict_current_risk(df_feat, clf, le)
    fc    = forecast_prices(df_feat, reg, clf, le, days=30)
    steps.append(f"[OK] Current risk     : {risk}")
    steps.append(f"[OK] Forecast rows    : {len(fc)}")
    steps.append(f"     Date range       : {fc['Date'].min().date()} to {fc['Date'].max().date()}")
    steps.append(f"     End price        : ${fc['Predicted_Close'].iloc[-1]:.2f}")
    steps.append(f"     Risk breakdown   : {fc['Predicted_Risk'].value_counts().to_dict()}")
except Exception as e:
    steps.append(f"[FAIL] Prediction: {e}"); print("\n".join(steps)); sys.exit(1)

print("\n".join(steps))
print()
print("=" * 45)
print("  ALL PIPELINE CHECKS PASSED")
print("=" * 45)
print("  Run:  streamlit run app.py")
print("=" * 45)
