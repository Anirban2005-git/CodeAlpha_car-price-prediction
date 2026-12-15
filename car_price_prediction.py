
# =====================================================
# CAR PRICE PREDICTION USING MACHINE LEARNING
# STAGE 9: USER INPUT PREDICTION
# =====================================================

import pandas as pd
import joblib

# 1. LOAD PREPROCESSOR AND BEST MODEL
print("\n1. LOADING TRAINED MODEL")

preprocessor = joblib.load("model/preprocessor.pkl")
best_model = joblib.load("model/best_model.pkl")

print("Model loaded successfully!")

# 2. TAKE USER INPUT
print("\n2. ENTER CAR DETAILS")

car_name = input("Enter Car Name: ")

present_price = float(input("Enter Present Price (in lakhs): "))
driven_kms = float(input("Enter Kilometres Driven: "))

fuel_type = input(
    "Enter Fuel Type (Petrol/Diesel/CNG): "
).strip().capitalize()

selling_type = input(
    "Enter Selling Type (Dealer/Individual): "
).strip().capitalize()

transmission = input(
    "Enter Transmission (Manual/Automatic): "
).strip().capitalize()

owner = int(input("Enter Number of Previous Owners: "))
car_age = int(input("Enter Car Age in Years: "))

# 3. CREATE INPUT DATAFRAME
car_data = pd.DataFrame([{
    "Car_Name": car_name,
    "Present_Price": present_price,
    "Driven_kms": driven_kms,
    "Fuel_Type": fuel_type,
    "Selling_type": selling_type,
    "Transmission": transmission,
    "Owner": owner,
    "Car_Age": car_age
}])

# 4. PREPROCESS INPUT DATA
print("\n3. PROCESSING CAR DETAILS")

car_encoded = pd.DataFrame(
    preprocessor.transform(car_data),
    columns=preprocessor.get_feature_names_out()
)

print("Car details processed successfully!")

# 5. PREDICT CAR PRICE
print("\n4. PREDICTING CAR PRICE")

predicted_price = best_model.predict(car_encoded)[0]

print("\n===================================")
print("       CAR PRICE PREDICTION")
print("===================================")
print("Car Name:", car_name)
print("Present Price: Rs.", present_price, "Lakhs")
print("Predicted Selling Price: Rs.",
      round(predicted_price, 2), "Lakhs")
print("===================================")

print("\nSTAGE 9 COMPLETED SUCCESSFULLY!")
