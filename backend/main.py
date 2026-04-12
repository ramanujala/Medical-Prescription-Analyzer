from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import pipeline
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Prescription Analyzer API")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB setup (adjust URL as needed)
MONGO_URL = "mongodb://localhost:27017"
client = None
db = None

@app.on_event("startup")
async def startup_db_client():
    global client, db
    try:
        client = AsyncIOMotorClient(MONGO_URL, serverSelectionTimeoutMS=2000)
        # Verify connection
        await client.server_info()
        db = client.prescription_analyzer
        logger.info("Connected to MongoDB!")
    except Exception as e:
        logger.error(f"Could not connect to MongoDB: {e}")
        # We won't crash the app, but DB operations will fail or be skipped

@app.on_event("shutdown")
async def shutdown_db_client():
    if client:
        client.close()

@app.get("/")
def read_root():
    return {"message": "Welcome to AI Prescription Analyzer API"}

@app.post("/api/analyze")
async def analyze_prescription_endpoint(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        # Step 1. Input Image
        image_bytes = await file.read()
        
        # Fire combined pipeline (Steps 2-5)
        analysis_result = pipeline.process_prescription(image_bytes)
        
        # Include metadata
        document = {
            **analysis_result,
            "filename": file.filename,
            "upload_date": datetime.utcnow()
        }
        
        # Save to MongoDB asynchronously
        if db is not None:
            await db.prescriptions.insert_one(document)
            
        # MongoDB inserts add an _id which is not JSON serializable by default
        if "_id" in document:
            document["_id"] = str(document["_id"])
            
        return document

    except Exception as e:
        logger.error(f"Error processing prescription: {e}")
        raise HTTPException(status_code=500, detail=str(e))
