from datetime import datetime

from sqlalchemy import Integer, String, Text, DECIMAL, DateTime
from sqlalchemy.orm import Mapped, mapped_column

from db.database import Base


class PredictRecord(Base):
    __tablename__ = 'llm_predict_records'

    id:Mapped[int]=mapped_column(Integer,primary_key=True,autoincrement=True,comment='样本ID')
    phone_desc: Mapped[str] = mapped_column(String(200), nullable=False, comment="手机型号描述")
    true_label:Mapped[str] = mapped_column(String(50), nullable=False, comment="真实价格档位")
    predict_label: Mapped[str] = mapped_column(String(50), nullable=False, comment="预测价格档位")
    reason: Mapped[str] = mapped_column(Text, nullable=False, comment="大模型估价理由")
    confidence: Mapped[float] = mapped_column(DECIMAL(5, 4), nullable=False,
                                              comment="预测置信度（最高类别概率，范围 0~1）")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow, comment="提交日期")



