import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Inventory Dashboard", layout="wide")

# ------------------ LOAD ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/inventory.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month
    return df

df = load_data()

model = pickle.load(open("model/model.pkl", "rb"))

# ------------------ TITLE ------------------
st.title("📦 Smart Inventory Dashboard")

# ------------------ SIDEBAR ------------------
st.sidebar.header("🔮 Predict Demand")

price = st.sidebar.number_input("Price", 1, 1000, 100)
inventory_level = st.sidebar.number_input("Inventory Level", 1, 500, 50)
month = st.sidebar.slider("Month", 1, 12, 6)

if st.sidebar.button("Predict"):
    prediction = model.predict([[price, inventory_level, month]])
    st.sidebar.success(f"📊 Predicted Sales: {prediction[0]:.2f}")

# ------------------ KPIs ------------------
col1, col2, col3 = st.columns(3)

col1.metric("💰 Total Sales", int(df['Units Sold'].sum()))
col2.metric("📦 Total Stock", int(df['Inventory Level'].sum()))
col3.metric("💲 Avg Price", round(df['Price'].mean(), 2))

# ------------------ PROFIT ANALYSIS ------------------
st.subheader("💰 Profit Analysis")

df['Profit'] = df['Units Sold'] * 0.3

profit_trend = df.groupby("Month")["Profit"].sum().reset_index()

st.metric("Total Profit", f"{df['Profit'].sum():.2f}")

fig_profit = px.bar(profit_trend, x="Month", y="Profit", title="Monthly Profit")
st.plotly_chart(fig_profit, use_container_width=True)

# ------------------ FILTER ------------------
st.sidebar.header("🔍 Filter Data")

selected_month = st.sidebar.selectbox("Select Month", sorted(df['Month'].unique()))
filtered_df = df[df['Month'] == selected_month]

# ------------------ CHARTS ------------------
st.subheader("📈 Sales Trend")
sales_trend = df.groupby("Month")["Units Sold"].sum().reset_index()
fig1 = px.line(sales_trend, x="Month", y="Units Sold", markers=True)
st.plotly_chart(fig1, use_container_width=True)

st.subheader("📦 Stock Distribution")
fig3 = px.histogram(df, x="Inventory Level", nbins=20)
st.plotly_chart(fig3, use_container_width=True)

# ------------------ ALERTS ------------------
st.subheader("⚠️ Low Stock Alert")
low_stock = df[df['Inventory Level'] < 20]
st.dataframe(low_stock)

# ------------------ TOP PRODUCTS ------------------
st.subheader("🏆 Top Selling Products")
top_products = df.sort_values(by="Units Sold", ascending=False).head(10)
st.dataframe(top_products)

# ------------------ DOWNLOAD ------------------
st.subheader("⬇️ Download Report")

csv = df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Full Dataset",
    data=csv,
    file_name="inventory_report.csv",
    mime='text/csv',
)

st.markdown("---")
st.caption("Built with ❤️ using Streamlit")