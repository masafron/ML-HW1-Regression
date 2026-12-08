import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# load model and data
with open("model.pickle", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
medians = saved["medians"]
features = saved["features"]

eda = pd.read_csv("eda_data.csv")

st.title("Car Price Prediction")
st.write("Ridge model, alpha=1000")

# tabs
tab1, tab2, tab3 = st.tabs(["EDA", "Predict", "Model weights"])

# ===================== EDA =====================
with tab1:
    st.header("Basic plots")

    # price distribution
    st.subheader("Selling price")
    fig, ax = plt.subplots()
    ax.hist(eda["selling_price"], bins=40, edgecolor="black")
    ax.set_xlabel("price")
    ax.set_ylabel("count")
    st.pyplot(fig)
    plt.close()

    # year vs price
    st.subheader("Year vs price")
    fig, ax = plt.subplots()
    ax.scatter(eda["year"], eda["selling_price"], alpha=0.3, s=10)
    ax.set_xlabel("year")
    ax.set_ylabel("price")
    st.pyplot(fig)
    plt.close()

    # max power vs price
    st.subheader("Max power vs price")
    fig, ax = plt.subplots()
    ax.scatter(eda["max_power"], eda["selling_price"], alpha=0.3, s=10)
    ax.set_xlabel("max_power")
    ax.set_ylabel("price")
    st.pyplot(fig)
    plt.close()

    # transmission
    st.subheader("Price by transmission")
    fig, ax = plt.subplots()
    eda.boxplot(column="selling_price", by="transmission", ax=ax)
    plt.suptitle("")
    st.pyplot(fig)
    plt.close()

    # fuel
    st.subheader("Price by fuel")
    fig, ax = plt.subplots()
    eda.boxplot(column="selling_price", by="fuel", ax=ax)
    plt.suptitle("")
    st.pyplot(fig)
    plt.close()

# ===================== Predict =====================
with tab2:
    st.header("Predict price")

    mode = st.radio("How to input?", ["One car", "CSV file"])

    if mode == "One car":
        # number inputs
        year = st.number_input("year", min_value=1990, max_value=2025, value=2015)
        km_driven = st.number_input("km_driven", min_value=0, max_value=500000, value=50000)
        mileage = st.number_input("mileage (kmpl)", min_value=5.0, max_value=40.0, value=19.0)
        engine = st.number_input("engine (cc)", min_value=500, max_value=5000, value=1200)
        max_power = st.number_input("max_power (bhp)", min_value=20.0, max_value=400.0, value=80.0)

        # category inputs
        fuel = st.selectbox("fuel", ["Petrol", "Diesel", "CNG", "LPG"])
        seller_type = st.selectbox("seller_type", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("transmission", ["Manual", "Automatic"])
        owner = st.selectbox("owner", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
        seats = st.selectbox("seats", [2, 4, 5, 6, 7, 8, 9, 10, 14])

        if st.button("Predict"):
            # make one row
            row = pd.DataFrame([{
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
            }])

            # fill na with medians if any
            for col in ["year", "km_driven", "mileage", "engine", "max_power", "seats"]:
                if row[col].isna().any():
                    row[col] = row[col].fillna(medians.get(col, 0))

            pred = model.predict(row)[0]
            st.success(f"Predicted price: {int(pred):,} INR")

    else:
        # csv upload
        uploaded = st.file_uploader("Upload CSV with features", type="csv")
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.write("Uploaded:")
            st.dataframe(df.head())

            # check columns
            missing = [c for c in features if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                # fill na
                for col in ["year", "km_driven", "mileage", "engine", "max_power", "seats"]:
                    if col in df.columns and df[col].isna().any():
                        df[col] = df[col].fillna(medians.get(col, 0))

                preds = model.predict(df[features])
                df["predicted_price"] = preds.astype(int)
                st.write("Predictions:")
                st.dataframe(df)
                st.download_button(
                    "Download CSV with predictions",
                    df.to_csv(index=False),
                    "predictions.csv",
                    "text/csv",
                )

# ===================== Weights =====================
with tab3:
    st.header("Model coefficients")

    # get coef from last step
    ridge = model.named_steps["model"]
    coefs = ridge.coef_

    # get feature names after ohe
    prep = model.named_steps["preprocessor"]
    try:
        names = prep.get_feature_names_out()
    except Exception:
        names = [f"f{i}" for i in range(len(coefs))]

    # make dataframe
    coef_df = pd.DataFrame({
        "feature": names,
        "coef": coefs,
    })
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False)

    st.dataframe(coef_df)

    # top 15 bar
    st.subheader("Top 15 by abs value")
    top = coef_df.head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["coef"])
    ax.set_xlabel("coefficient")
    ax.invert_yaxis()
    st.pyplot(fig)
    plt.close()
