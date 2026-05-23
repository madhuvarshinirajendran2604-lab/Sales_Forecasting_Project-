import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Title
st.title("Sales Forecasting Project")

# Load Dataset
df = pd.read_csv("train.csv")

# Show Dataset
st.subheader("Dataset Preview")
st.write(df.head())

# Sales Trend Graph
st.subheader("Sales Trend")

fig1, ax1 = plt.subplots(figsize=(10,5))

ax1.plot(df['Sales'])

ax1.set_title("Sales Trend")

ax1.set_xlabel("Rows")

ax1.set_ylabel("Sales")

st.pyplot(fig1)

# Convert Date
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)

# Extract Month
df['Month'] = df['Order Date'].dt.month

# Monthly Sales
monthly_sales = df.groupby('Month')['Sales'].sum()

# Monthly Sales Graph
st.subheader("Monthly Sales Analysis")

fig2, ax2 = plt.subplots(figsize=(10,5))

monthly_sales.plot(kind='bar', ax=ax2)

ax2.set_title("Monthly Sales")

ax2.set_xlabel("Month")

ax2.set_ylabel("Total Sales")

st.pyplot(fig2)

# Create Feature
df['Day'] = range(1, len(df)+1)

X = df[['Day']]
y = df['Sales']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
score = r2_score(y_test, predictions)

st.subheader("Model Accuracy")

st.write(score)

# Actual vs Predicted Graph
st.subheader("Actual vs Predicted Sales")

fig3, ax3 = plt.subplots(figsize=(10,5))

ax3.plot(y_test.values, label='Actual Sales')

ax3.plot(predictions, label='Predicted Sales')

ax3.legend()

st.pyplot(fig3)