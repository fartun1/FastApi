import json
import os
from fastapi import FastAPI, Depends, HTTPException, Header, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
import joblib
import firebase_admin
from firebase_admin import credentials, firestore, auth
from predict_logic import preprocess_and_predict
from datetime import datetime
import pandas as pd
from typing import List, Optional
from pydantic import BaseModel, Field, conint, confloat
from firebase_admin.exceptions import FirebaseError
import numpy as np
from datetime import datetime, timezone
import logging

logging.basicConfig(level=logging.INFO)

# Initialize Firebase
SERVICE_ACCOUNT_KEY = os.getenv("FIREBASE_KEY_PATH", "service-account-key.json")

# Read Firebase key from environment variable
# Firebase initialization
firebase_key_json = os.getenv("FIREBASE_KEY_JSON")

if firebase_key_json:
    # Case 1: Running on Render (env var contains JSON string)
    cred_dict = json.loads(firebase_key_json)
    cred = credentials.Certificate(cred_dict)
else:
    # Case 2: Running locally (load from file)
    if not os.path.exists("service-account-key.json"):
        raise RuntimeError("No Firebase credentials found. Set FIREBASE_KEY_JSON or provide service-account-key.json")
    cred = credentials.Certificate("service-account-key.json")

firebase_admin.initialize_app(cred)
db = firestore.client()
print("Firebase initialized successfully")

app = FastAPI(
    title="Insomnia Predictor API",
    description="API for predicting insomnia risk with proper range validation",
    version="1.1.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (you can restrict this to specific domains later)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load ML models at startup
try:
    model_inso = joblib.load("models/insomnia_randomforest_model.pkl")
    print("ML model loaded successfully")
except Exception as e:
    print(f"Failed to load ML model: {str(e)}")
    raise RuntimeError(f"Failed to load ML model: {str(e)}")

# Token verification dependency
async def verify_token(authorization: str = Header(..., description="Bearer token")):
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token format. Use 'Bearer <token>'"
        )
    
    token = authorization.split(" ")[1]
    try:
        decoded_token = auth.verify_id_token(token)
        return decoded_token['uid']  # Return Firebase UID
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {str(e)}"
        )
    except FirebaseError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Firebase error: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Token verification failed: {str(e)}"
        )
    

class InputData(BaseModel):
    Age: int = Field(..., gt=1, lt=120, example=35)
    Gender: int = Field(..., ge=1, le=2, example=1)
    Depression: int = Field(
        ..., 
        ge=0, le=3,
        example=0,
        description="0: Not at all, 1: Several days, 2: More than half the days, 3: Nearly every day"
    )
    SleepTroubleOrOversleep: int = Field(
        ..., 
        ge=0, le=3,
        example=1,
        description="0: Not at all, 1: Several days, 2: More than half the days, 3: Nearly every day"
    )
    TiredOrLowEnergy: int = Field(
        ..., 
        ge=0, le=3,
        example=2,
        description="0: Not at all, 1: Several days, 2: More than half the days, 3: Nearly every day"
    )
    Diabetes: int = Field(..., ge=0, le=1, example=0)
    Smoker: int = Field(..., ge=0, le=1, example=0)
    BMI: float = Field(..., gt=10, lt=50, example=24.5)
    SleepDuration: float = Field(..., gt=2, lt=12, example=6.5)

 # Use Pydantic v2 model_config instead of deprecated Config
    model_config = ConfigDict(extra='forbid')

class PredictionResponse(BaseModel):
    result: str
    probability: float
    prediction_id: str
    timestamp: str
    recommendation: str

class PredictionHistoryItem(BaseModel):
    id: str
    user_id: str
    timestamp: str
    inputs: dict
    result: str
    probability: float
    recommendation: str

def generate_recommendation(prediction: int, probability: float, inputs: dict) -> str:
    """Generate personalized recommendations based on prediction results"""
    recommendations = []
    
    # High risk recommendations
    if prediction == 1:
        recommendations.append("Consult a sleep specialist immediately")
        
        # Sleep duration specific
        if inputs["SleepDuration"] < 6:
            recommendations.append("💤 Aim for 7-9 hours of sleep nightly - try gradual increase of 30 min/night")
        elif inputs["SleepDuration"] > 9:
            recommendations.append(" Avoid oversleeping - set consistent wake-up times")
        
        # Depression related
        if inputs["Depression"] >= 2:
            recommendations.append(" Consider cognitive behavioral therapy for insomnia (CBT-I)")
        
        # BMI related
        if inputs["BMI"] >= 30:
            recommendations.append(" Work with a nutritionist to develop a healthy eating plan")
        elif inputs["BMI"] < 18.5:
            recommendations.append("Increase calorie intake with nutrient-dense foods")
    
    # Low risk recommendations
    else:
        recommendations.append(" Maintain your healthy sleep habits")
        
        # Preventative suggestions
        if inputs["SleepDuration"] < 7:
            recommendations.append(" Consider increasing sleep duration to 7-8 hours for optimal health")
        
        if inputs["TiredOrLowEnergy"] >= 1:
            recommendations.append("Address daytime fatigue with light exercise and hydration")
    
    # Universal recommendations
    if inputs["Smoker"] == 1:
        recommendations.append(" Quit smoking - nicotine disrupts sleep architecture")
    
    if inputs["SleepTroubleOrOversleep"] >= 2:
        recommendations.append("Implement digital curfew 1 hour before bedtime")
    
    # Format as bullet points
    return "\n• ".join([""] + recommendations)

@app.get("/", include_in_schema=False)
def read_root():
    return {"message": "Insomnia Risk Predictor API is running"}

@app.post("/predict", 
          response_model=PredictionResponse,
          summary="Predict insomnia risk",
          description="Predict insomnia risk with proper range validation for all inputs")
async def predict(data: InputData, uid: str = Depends(verify_token)):
    try:
        # Get prediction
        prediction, probability = preprocess_and_predict(data, model_inso)
        result = " High Risk of Insomnia" if prediction == 1 else "Low Risk of Insomnia"
        prob_float = float(round(probability, 2))
        
        # Generate recommendation
        recommendation = generate_recommendation(
            prediction, 
            probability,
            data.model_dump()  # Use model_dump() instead of dict()
        )
        
        # Prepare prediction data with timezone-aware datetime
        prediction_data = {
            "user_id": uid,
            "timestamp": datetime.now(timezone.utc),  # Timezone-aware UTC
            "inputs": data.model_dump(),  # Use model_dump()
            "result": result,
            "probability": prob_float,
            "recommendation": recommendation
        }
        logging.info(f"Saving prediction data: {prediction_data}")  # Log the data being saved
        # Store in Firestore
        pred_ref = db.collection("predictions").document()
        pred_ref.set(prediction_data)
        
        return {
            "result": result,
            "probability": prob_float,
            "prediction_id": pred_ref.id,
            "timestamp": prediction_data["timestamp"].isoformat(),
            "recommendation": recommendation
        }
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Validation error: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/predictions", 
         response_model=List[PredictionHistoryItem],
         summary="Get user prediction history",
         description="Retrieve prediction history for the authenticated user")
async def get_predictions(uid: str = Depends(verify_token),
                          limit: int = 10,
                          offset: int = 0):
    try:
        predictions = []
        query = db.collection("predictions") \
            .where("user_id", "==", uid) \
            .order_by("timestamp", direction=firestore.Query.DESCENDING) \
            .limit(limit) \
            .offset(offset)
        
        docs = query.stream()
        
        for doc in docs:
            pred = doc.to_dict()
            predictions.append({
                "id": doc.id,
                "user_id": pred["user_id"],
                "timestamp": pred["timestamp"].isoformat(),
                "inputs": pred["inputs"],
                "result": pred["result"],
                "probability": pred["probability"],
                "recommendation": pred["recommendation"]
            })
            
        return predictions
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve predictions: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)