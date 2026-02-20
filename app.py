from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

# Define the input feature names (must match training order)
feature_names = [
    'Year', 'Kilometer', 'Engine', 'Max Power', 'Max Torque', 'Length', 'Width',
    'Height', 'Seating Capacity', 'Fuel Tank Capacity',
    # Encoded categorical columns
    'Make_Honda', 'Make_Hyundai', 'Make_Maruti Suzuki', 'Make_Toyota', 'Make_Mahindra',
    'Fuel Type_Diesel', 'Fuel Type_Petrol', 'Transmission_Manual',
    'Owner_First', 'Owner_Second', 'Seller Type_Individual',
    'Drivetrain_FWD', 'Drivetrain_RWD'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Numeric inputs
        Year = float(request.form['Year'])
        Kilometer = float(request.form['Kilometer'])
        Engine = float(request.form['Engine'])
        MaxPower = float(request.form['MaxPower'])
        MaxTorque = float(request.form['MaxTorque'])
        Length = float(request.form['Length'])
        Width = float(request.form['Width'])
        Height = float(request.form['Height'])
        SeatingCapacity = float(request.form['SeatingCapacity'])
        FuelTankCapacity = float(request.form['FuelTankCapacity'])

        # Categorical inputs
        Make = request.form['Make']
        FuelType = request.form['FuelType']
        Transmission = request.form['Transmission']
        Owner = request.form['Owner']
        SellerType = request.form['SellerType']
        Drivetrain = request.form['Drivetrain']

        # Create dummy variables manually
        input_data = dict.fromkeys(feature_names, 0)

        input_data['Year'] = Year
        input_data['Kilometer'] = Kilometer
        input_data['Engine'] = Engine
        input_data['Max Power'] = MaxPower
        input_data['Max Torque'] = MaxTorque
        input_data['Length'] = Length
        input_data['Width'] = Width
        input_data['Height'] = Height
        input_data['Seating Capacity'] = SeatingCapacity
        input_data['Fuel Tank Capacity'] = FuelTankCapacity

        # One-hot encoding for categorical variables
        if f'Make_{Make}' in input_data:
            input_data[f'Make_{Make}'] = 1
        if f'Fuel Type_{FuelType}' in input_data:
            input_data[f'Fuel Type_{FuelType}'] = 1
        if f'Transmission_{Transmission}' in input_data:
            input_data[f'Transmission_{Transmission}'] = 1
        if f'Owner_{Owner}' in input_data:
            input_data[f'Owner_{Owner}'] = 1
        if f'Seller Type_{SellerType}' in input_data:
            input_data[f'Seller Type_{SellerType}'] = 1
        if f'Drivetrain_{Drivetrain}' in input_data:
            input_data[f'Drivetrain_{Drivetrain}'] = 1

        # Convert to dataframe to match model input
        df_input = pd.DataFrame([input_data])

        prediction = model.predict(df_input)[0]

        return render_template('index.html', prediction_text=f'Estimated Car Price: ₹{prediction:,.2f}')

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
