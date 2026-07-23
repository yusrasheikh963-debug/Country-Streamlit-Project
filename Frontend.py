# import streamlit as st
# import pandas as pd
# import joblib
# from sklearn.preprocessing import StandardScaler
# from sklearn.linear_model import LogisticRegression

# df = pd.read_csv("Countries.csv")

# X = df.drop("life_expectancy", axis=1)
# y = df["life_expectancy"]

# X = pd.get_dummies(X)

# scaler = StandardScaler()
# X = scaler.fit_transform(X)

# model = LogisticRegression()
# model.fit(X, y)

# joblib.dump(model, "LR_model.pkl")
# joblib.dump(scaler, "scaler.pkl")
# joblib.dump(X.columns, "columns.pkl")

# # Load Model
# model = joblib.load("LR_model.pkl")
# scaler = joblib.load("scaler.pkl")
# df_encoded = joblib.load("columns.pkl")

# st.set_page_config(
#     page_title="Country Data Prediction",
#     layout="centered"
# )

# st.title("Country Data Prediction")
# st.write("Enter Country Details")

# country = st.text_input("Country")

# continent = st.selectbox(
#     "Continent",
#     [
#         "Asia",
#         "Europe",
#         "Africa",
#         "America",
#         "Oceania"
#     ]
# )

# region = st.text_input("Region")

# population = st.number_input(
#     "Population",
#     min_value=0,
#     value=1000000
# )

# gdp = st.number_input(
#     "GDP",
#     min_value=0.0,
#     value=1000000000.0
# )

# inflation = st.number_input(
#     "Inflation",
#     value=5.0
# )

# life_expectancy = st.number_input(
#     "Life Expectancy",
#     value=70.0
# )

# internet_pct = st.number_input(
#     "Internet Percentage",
#     min_value=0.0,
#     max_value=100.0,
#     value=50.0
# )

# if st.button("Predict"):

#     try:
#         # Create DataFrame
#         input_data = pd.DataFrame({
#             "country": [country],
#             "continent": [continent],
#             "region": [region],
#             "population": [population],
#             "gdp": [gdp],
#             "inflation": [inflation],
#             "life_expectancy": [life_expectancy],
#             "internet_pct": [internet_pct]
#         })

#         # One Hot Encoding
#         input_data = pd.get_dummies(input_data)

#         # Add Missing Columns
#         for col in df_encoded:
#             if col not in input_data.columns:
#                 input_data[col] = 0

#         # Keep Same Column Order
#         input_data = input_data[df_encoded]

#         # Scale Numerical Features
#         numerical_columns = [
#             "population",
#             "gdp",
#             "inflation",
#             "life_expectancy",
#             "internet_pct"
#         ]

#         input_data[numerical_columns] = scaler.transform(
#             input_data[numerical_columns]
#         )

#         # Prediction
#         prediction = model.predict(input_data)

#         st.success(f"Prediction : {prediction[0]}")

#     except Exception as e:
#         st.error(f"Error : {e}")

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# Load Dataset
df = pd.read_csv("Countries.csv")


# Required columns only
df = df[
    [
        "country",
        "continent",
        "region",
        "population",
        "gdp",
        "inflation",
        "internet_pct",
        "life_expectancy"
    ]
]


# Remove missing values
df = df.dropna()


# Features and Target

X = df.drop("life_expectancy", axis=1)
y = df["life_expectancy"]


# One Hot Encoding

X = pd.get_dummies(X)


# Save column names
columns = X.columns


# Scaling

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# Train Model

model = LinearRegression()

model.fit(X_scaled, y)


# Check accuracy

prediction = model.predict(X_scaled)

print("MAE :", mean_absolute_error(y, prediction))
print("R2 Score :", r2_score(y, prediction))


# Save Model Files

joblib.dump(model, "LR_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(columns, "columns.pkl")


print("Model Saved Successfully")

import streamlit as st
import pandas as pd
import joblib


# Load Model

model = joblib.load("LR_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")


st.set_page_config(
    page_title="Country Life Expectancy Prediction",
    layout="centered"
)


st.title("Country Life Expectancy Prediction")

st.write("Enter Country Details")


country = st.text_input("Country")


continent = st.selectbox(
    "Continent",
    [
        "Asia",
        "Europe",
        "Africa",
        "America",
        "Oceania"
    ]
)


region = st.text_input("Region")


population = st.number_input(
    "Population",
    min_value=0,
    value=1000000
)


gdp = st.number_input(
    "GDP",
    min_value=0.0,
    value=1000000000.0
)


inflation = st.number_input(
    "Inflation",
    value=5.0
)


internet_pct = st.number_input(
    "Internet Percentage",
    min_value=0.0,
    max_value=100.0,
    value=50.0
)



if st.button("Predict"):

    try:

        # Create Input Data

        input_data = pd.DataFrame({

            "country":[country],
            "continent":[continent],
            "region":[region],
            "population":[population],
            "gdp":[gdp],
            "inflation":[inflation],
            "internet_pct":[internet_pct]

        })


        # Encoding

        input_data = pd.get_dummies(input_data)


        # Match training columns

        input_data = input_data.reindex(
            columns=columns,
            fill_value=0
        )


        # Scaling

        input_scaled = scaler.transform(input_data)



        # Prediction

        result = model.predict(input_scaled)



        st.success(
            f"Predicted Life Expectancy: {result[0]:.2f} years"
        )


    except Exception as e:

        st.error(e)