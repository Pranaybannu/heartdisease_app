import pandas as pd
import numpy as np
import streamlit as st
import os
import pickle
import joblib

with open(r'C:\Users\prana\Downloads\ml lfc\models\scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)  ##stndardscaler loading

with open(r"C:\Users\prana\Downloads\ml lfc\models\selected_features.txt",'r') as f:

    selected_features = [i.strip() for i in f]  ##gettign trained features

##preprocessing the input test data for performing prediction
df = pd.read_csv(r'C:\Users\prana\Downloads\ml lfc\heart.csv')

num_cols = df.select_dtypes(include=['int','float']).columns.drop('HeartDisease').tolist()

age = st.number_input(label = 'Age',min_value=12, max_value=100)
resting_bp = st.number_input('RestingBP')
cholestrol = st.number_input('Cholesterol')
fastingbs = st.number_input('fastingbs >120mg/ml',min_value=0,max_value=1,step=1)
max_hr = st.number_input('MaxHR')
oldpeak = st.number_input('Oldpeak')

###label encoding categorical columns
cat_cols = df.select_dtypes(include='object').columns.tolist()
sex = st.selectbox('Sex',[0,1])
chest_pain = st.selectbox('ChestPainType',['ASY','ATA','NAP'])
restingecg = st.selectbox('RestingECG',['Normal','LVH','ST'])
exerciseangina = st.selectbox('ExerciseAngina',['N','Y'])
stslope = st.selectbox('ST_Slope',['Up','Flat'])

if st.button('predict'):
    ##getting numerical columns for scaling
    num_features = [age,resting_bp,cholestrol,fastingbs,max_hr,oldpeak]
    ##creating num_df
    num_df = pd.DataFrame([num_features],columns=num_cols)
    num_scaled = scaler.transform(num_df)

    sex_encoded = [1 if sex=='M' else 0]
    chest_pain_encoded = [1 if chest_pain=='ATA'else 0,
                          1 if chest_pain=='NAP' else 0]
    restingecg_encoded = [1 if restingecg=='LVH' else 0,
                          1 if restingecg=='ST' else 0]
    exerciseangina_encode = [1 if exerciseangina=='Y' else 0]
    st_slope_encode = [1 if stslope == 'Flat' else 0,
                       1 if stslope=='Up' else 0]

##input vector for performing prediction
    input_vector = np.hstack([num_scaled.flatten(),sex_encoded,chest_pain_encoded,restingecg_encoded,exerciseangina_encode,st_slope_encode])
    all_features = num_cols + ['Sex_M','ChestPain_ATA','ChestPain_NAP','RestingECG_LVH','RestingECG_ST','ExerciseAngina_Y','ST_Slope_Flat','ST_Slope_Up']
    input_df = pd.DataFrame([input_vector],columns=all_features)

    selected = input_df[selected_features].values
    ##loading models
    model = joblib.load(r'C:\Users\prana\Downloads\ml lfc\models\Xgboost_best.pkl')

    prediction = model.predict(selected)

    if prediction ==1:
        st.error('HIGH RISK OF HEART DISEASE')
    else:
        st.success('LOW RISK OF HEART DISEASE')

