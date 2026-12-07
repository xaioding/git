from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import uvicorn
from fastapi import FastAPI, Depends
from sqlalchemy import desc
from sqlalchemy.orm import Session

from db.database import Base, engine, get_db
from db.model import PredictRecord
from llm.predictor import DeepseekPredictor
from schemas.phone import LLMPredictResponse, PhoneFeatures, LLMRecordOut

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "手机价格预测.csv"
llm_services = {}





@asynccontextmanager
async def lifespan(app: FastAPI):

    Base.metadata.create_all(bind=engine)

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"未找到参考数据集⽂件，请检查是否存在：{CSV_PATH}")
    llm_services["predictor"] = DeepseekPredictor(
        csv_file=CSV_PATH,
        api_key="sk-bb89be2c3bfc490da78f520b46e26baa"
    )
    yield

    llm_services.clear()

app = FastAPI(
title = "转转二手手机回收平台",
    description="换新手机，旧的上转转回收，高价又省心",
    version = "0.0.1Beta",
    lifespan=lifespan
)

@app.get("/health",summary="服务健康检查")
async def health_check():
    return {"status": "欢迎来到转转二手回收平台"}




@app.post("/predict",response_model=LLMPredictResponse,summary="单台手机价格预测")
def predict(phone:PhoneFeatures,db: Session = Depends(get_db)):
    try:
        features = phone.model_dump(exclude={"phone_desc","price_range"})
        result = llm_services["predictor"].predict(features)

        record = PredictRecord(
            phone_desc=phone.phone_desc,
            true_label=phone.price_range,
            predict_label=result['price_label'],
            reason=result['reason'],
            confidence=result['price_prob']
        )
        db.add(record)
        db.commit()

        return result

    except Exception as e:
        raise e

@app.get("/records",response_model=List[LLMRecordOut],summary="查询大模型历史预测记录")
def get_predict_records(limit:int=20,db: Session = Depends(get_db)):
    records = (
        db.query(PredictRecord).order_by(desc(PredictRecord.created_at)).limit(limit).all()

    )
    return records



if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000,reload=True)