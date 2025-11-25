import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
import shap

# -------------------------------
# 1) 读取 CatBoost 模型
# -------------------------------
model = CatBoostClassifier()
model.load_model("catboost_model.cbm")

# 假设这些是你模型训练时的特征列
feature_names = [
    "Angle","ASA", "cTEE_Quiet_RLS", "cTEE_VM_RLS", "cTTE_RLS", "HM_SP", "HP",	"PFO_HC", "PFO_HCP", "PFO_LC", "PFO_LCP", "PFO_Quiet_H", "PFO_Quiet_L", "PFO_VM_H", "SP_T", "SS_H", "SS_T"
  # 根据你实际特征修改
]

# 定义分类列
categorical_cols = ["ASA","cTEE_Quiet_RLS", "cTEE_VM_RLS", "cTTE_RLS", "HP"]  # 根据你训练时的分类变量修改

# 初始化 SHAP Explainer（CatBoost 专用）
explainer = shap.TreeExplainer(model)

# -------------------------------
# 2) 用户输入
# -------------------------------
def user_input_features():
    col1, col2, col3 = st.columns(3)

    with col1:
        Hp = st.selectbox("Hp", ["No", "Yes"])

    with col2:
        cTTE_RLS = st.selectbox("cTTE_RLS", ["None", "<10", "10–29", "≥30"])
        cTEE_VM_RLS = st.selectbox("cTEE_VM_RLS", ["None", "<10", "10–29", "≥30"])
        cTEE_Quiet_RLS = st.selectbox("cTEE_Quiet_RLS", ["No", "Yes"])
        ASA = st.selectbox("ASA", ["No", "Yes"])

    with col3:
        Angle = st.number_input("Angle", min_value=0.0, max_value=100.0, value=0.0)
    HM_SP = st.number_input("HM_SP", min_value=0.00, max_value=50.00, value=0.00)
    PFO_HC = st.number_input("PFO_HC", min_value=0.00, max_value=30.00, value=0.00)
    PFO_HCP = st.number_input("PFO_HCP", min_value=0.00, max_value=30.00, value=0.00)
    PFO_LC = st.number_input("PFO_LC", min_value=0.00, max_value=30.00, value=0.00)
    PFO_LCP = st.number_input("PFO_LCP", min_value=0.00, max_value=30.00, value=0.00)
    PFO_Quiet_H = st.number_input("PFO_Quiet_H", min_value=0.00, max_value=30.00, value=0.00)
    PFO_Quiet_L = st.number_input("PFO_Quiet_L", min_value=0.00, max_value=30.00, value=0.00)
    PFO_VM_H = st.number_input("PFO_VM_H", min_value=0.00, max_value=30.00, value=0.00)
    SP_T = st.number_input("SP_T", min_value=0.00, max_value=30.00, value=0.00)
    SS_T = st.number_input("SS_T", min_value=0.00, max_value=30.00, value=0.00)
    SS_H = st.number_input("SS_H", min_value=0.00, max_value=30.00, value=0.00)

    # 分类变量转字符串
    Hp= str(Hp)
    cTTE_RLS = str(cTTE_RLS)
    cTEE_VM_RLS = str(cTEE_VM_RLS)
    cTEE_Quiet_RLS = str( cTEE_Quiet_RLS)
    ASA = str(ASA)


    data = {
        "Hp": Hp,
        "cTTE_RLS": cTTE_RLS,
        "cTEE_VM_RLS": cTEE_VM_RLS,
        "cTEE_Quiet_RLS": cTEE_Quiet_RLS,
        "ASA": ASA,
        "SP_T": SP_T,
        "SS_T": SS_T,
        "SS_H": SS_H,
        "PFO_HC": PFO_HC,
        "PFO_HCP": PFO_HCP,
        "PFO_LC": PFO_LC,
        "PFO_LCP": PFO_LCP,
        "PFO_Quiet_H": PFO_Quiet_H,
        "PFO_Quiet_L": PFO_Quiet_L,
        "PFO_VM_H": PFO_VM_H,
        "Angle": Angle,
        "HM_SP": HM_SP,
    }

    return pd.DataFrame([data], columns=feature_names)

# -------------------------------
# 3) 主函数
# -------------------------------
def main():
    st.title("PFO-related stroke risk prediction calculator")
    st.write("## Please enter patient information to predict stroke risk")

    input_df = user_input_features()

    if st.button("Prediction"):
        try:
            # 临时把分类列转为字符串以避免 CatBoost 报错
            input_df_for_pool = input_df.copy()
            for col in categorical_cols:
                input_df_for_pool[col] = input_df_for_pool[col].astype(str)

            # 构造 Pool
            input_pool = Pool(input_df_for_pool, cat_features=categorical_cols)

            # 预测概率
            pred_prob = model.predict_proba(input_pool)[:,1][0]
            st.write(f"### Predicting the probability of stroke associated with PFO: {pred_prob:.2%}")

            # SHAP 解释
            shap_values = model.get_feature_importance(input_pool, type="ShapValues")
            baseline = shap_values[0, -1]
            shap_values = shap_values[:, :-1]

            expl = shap.Explanation(values=shap_values, base_values=baseline, feature_names=feature_names)

            # 瀑布图（单样本）
            st.subheader("SHAP Waterfall Plot")
            fig, ax = plt.subplots(figsize=(10,6))
            shap.plots.waterfall(expl[0], show=False)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"error: {str(e)}")
            st.write("输入 DataFrame 列名:", input_df.columns.tolist())
            st.write("模型期望列名:", feature_names)

if __name__ == "__main__":
    main()
