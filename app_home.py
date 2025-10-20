import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


def load_data():
    """데이터를 읽어옵니다."""
    return pd.read_csv('data/50_Startups.csv')


def run_home():
    """홈 화면을 렌더링합니다."""
    st.title('스타트업 수익 예측 앱 — 홈')

    st.markdown(
        """
        **앱 소개**

        이 앱은 `data/50_Startups.csv` 데이터를 사용하여 스타트업의 수익(Profit)을 예측하는 데모 애플리케이션입니다.
        - 좌측 메뉴의 `EDA`는 탐색적 데이터 분석을, `ML`은 모델 학습/예측 인터페이스를 제공합니다.

        아래는 데이터의 간단한 요약, 시각화 및 CSV 다운로드 버튼입니다.
        """
    )

    df = load_data()

    st.subheader('데이터 정보')
    st.write(f'행 수: {df.shape[0]}  열 수: {df.shape[1]}')
    st.dataframe(df.head())

    st.subheader('기초 통계')
    st.write(df.describe())

    st.subheader('State별 평균 Profit')
    state_mean = df.groupby('State')['Profit'].mean().sort_values(ascending=False)
    st.bar_chart(state_mean)

    st.subheader('Profit 분포')
    fig1, ax1 = plt.subplots()
    ax1.hist(df['Profit'], bins=20, color='tab:blue', edgecolor='black')
    ax1.set_xlabel('Profit')
    ax1.set_ylabel('Count')
    st.pyplot(fig1)

    st.subheader('R&D Spend vs Profit (State별 색상)')
    fig2, ax2 = plt.subplots()
    states = df['State'].unique()
    colors = ['tab:blue', 'tab:orange', 'tab:green']
    for s, c in zip(states, colors):
        sub = df[df['State'] == s]
        ax2.scatter(sub['R&D Spend'], sub['Profit'], label=s, alpha=0.8, color=c)
    ax2.set_xlabel('R&D Spend')
    ax2.set_ylabel('Profit')
    ax2.legend()
    st.pyplot(fig2)

    st.markdown('---')
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button('CSV 다운로드', data=csv, file_name='50_Startups.csv', mime='text/csv')

