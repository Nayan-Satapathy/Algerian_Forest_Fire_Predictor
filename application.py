import pandas
import pickle
from flask import Flask, request, render_template
app = Flask(__name__)

scaler = pickle.load(open('models/Scaler.pkl', 'rb'))
regmodel = pickle.load(open('models/LinearReg.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/predictor', methods = ['GET', 'POST'])
def predictdata():
    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))
        X = scaler.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
        predicted = regmodel.predict(X)
        return render_template('form.html', prediction = predicted[0])
    else:
        return render_template('form.html')
if __name__ == '__main__':
    app.run(debug = True)
