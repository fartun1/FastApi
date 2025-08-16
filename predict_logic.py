import numpy as np

def bmi_category(bmi: float) -> int:
  #  """Categorize BMI into standard categories"""
    if bmi < 18.5: 
        return 0  # Underweight
    elif bmi < 25: 
        return 1  # Normal weight
    elif bmi < 30: 
        return 2  # Overweight
    return 3  # Obese

def preprocess_and_predict(data, model_inso) -> (int, float): 
    try:
        # Validate BMI
        if data.BMI < 10 or data.BMI > 50:
            raise ValueError("BMI must be between 10 and 50")
            
        # Transform BMI to category
        bmi_cat = bmi_category(data.BMI)
        
        # Encode gender: 1=Male→0, 2=Female→1
        gender_encoded = 0 if data.Gender == 1 else 1

        # Create feature array in exact order expected by model
        features = [
            data.Age,
            gender_encoded,
            data.Depression,
            data.SleepTroubleOrOversleep,
            data.TiredOrLowEnergy,
            data.Diabetes,
            data.Smoker,
            data.BMI,
            data.SleepDuration,
            bmi_cat
        ]
        
        # Convert to numpy array with correct shape
        X = np.array([features])
        
        # Get prediction and probability
        prediction = model_inso.predict(X)[0]
        proba = model_inso.predict_proba(X)[0]
        
        # Probability of positive class (1 = High Risk)
        probability = proba[1]
        
        return prediction, probability
        
    except Exception as e:
        raise RuntimeError(f"Prediction error: {str(e)}")