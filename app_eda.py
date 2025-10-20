import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_data():
    return pd.read_csv('data/50_Startups.csv')


def run_eda():
    st.title('EDA(탐색적 데이터 분석)')

    df = load_data()

    st.subheader('데이터 미리보기')
    st.dataframe(df.head())

    st.subheader('컬럼 정보')
    info = pd.DataFrame({'dtype': df.dtypes, 'nulls': df.isnull().sum()})
    st.table(info)

    st.subheader('기초 통계')
    st.write(df.describe())

    st.subheader('컬럼별 분포')
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        st.write(f'### {col}')
        fig, ax = plt.subplots()
        ax.hist(df[col].dropna(), bins=20, color='tab:blue', edgecolor='black')
        st.pyplot(fig)

    st.subheader('State 별 Profit 분포 (박스플롯)')
    fig2, ax2 = plt.subplots()
    sns.boxplot(x='State', y='Profit', data=df, ax=ax2)
    st.pyplot(fig2)

    st.subheader('상관관계 히트맵')
    corr = df.select_dtypes(include=['int64', 'float64']).corr()
    fig3, ax3 = plt.subplots()
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax3)
    st.pyplot(fig3)

    st.markdown('---')
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button('CSV 다운로드 (EDA)', data=csv, file_name='50_Startups.csv', mime='text/csv')
