from fastapi import FastAPI
from fastapi.responses import JSONResponse
from utils.helper import load_model, predict
from utils.data_preprocessor import clean_text


app = FastAPI()
model, preprocessor = load_model("./artifacts/model.pkl", "./artifacts/vectorizer.pkl")



@app.get("/")
def home():
    return {"message": "Api for fake news detection", 
            "endpoints":['/predict', '/', '/health', '/metrics']}

@app.post('/predict')
def Predict(text:str):
    text = clean_text(text)
    pred, label = predict(text, model, preprocessor)
    return JSONResponse(status_code=200, content={"prediction class":pred, 'prediction label':label})


@app.get("/health")
def health():
    return {'status':'ok', 
            'model loaded': True if model else False}


@app.get("/metrics")
def metrics():
    return "No metrics found"


