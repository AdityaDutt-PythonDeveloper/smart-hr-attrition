from django.shortcuts import render, redirect
from tensorflow.keras.models import load_model
import numpy as np
import pandas as pd 
import joblib 
# Create your views here.

# load the model
model = load_model('predictor/model/employee-attrition_small_02.h5')

ss = joblib.load('predictor/model/scaler.pkl')

def predictor_view(request) :
    
    if request.method == 'POST' :
        income = float(request.POST['monthlyincome'])
        year_at_company = float(request.POST['yearatcompany'])
        job_satisfaction = float(request.POST['JobSatisfaction'])
        age = int(request.POST['age'])
        
        input_data = np.array([[income, year_at_company, job_satisfaction, age]])
        input_data_scaled = ss.transform(input_data)
        
        prediction = model.predict(input_data_scaled)
        
        result = 'Will Leave !' if prediction[0][0] > 0.5 else 'Will stay'
        print("Raw prediction value : " , float(prediction[0][0]))
        
        return render(request, 'result.html', {'result' : result})
        
    return render(request, 'index.html')