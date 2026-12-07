from datetime import datetime


from pydantic import BaseModel, Field, ConfigDict


class PhoneFeatures(BaseModel):
    phone_desc: str = Field(default="未命名二手机型", description="手机型号或备注描述", example="小米13 12G+256G 95新")
    price_range: int = Field(...,ge=0,le=3,description="真实价格档位：0-3")
    battery_power: float = Field(..., description="电池一次可储存的总能量(mAh)", example=1500)
    blue: int = Field(..., description="是否有蓝牙(0/1)", example=1)
    clock_speed: float = Field(..., description="微处理器执行指令的速度", example=2.0)
    dual_sim: int = Field(..., description="是否支持双卡(0/1)", example=1)
    fc: float = Field(..., description="前置摄像头百万像素", example=5)
    four_g: int = Field(..., description="是否有4G(0/1)", example=1)
    int_memory: float = Field(..., description="机身内存(GB)", example=32)
    m_dep: float = Field(..., description="移动深度/厚度(cm)", example=0.5)
    mobile_wt: float = Field(..., description="手机重量(g)", example=150)
    n_cores: int = Field(..., description="处理器内核数", example=8)
    pc: float = Field(..., description="主摄像头百万像素", example=12)
    px_height: float = Field(..., description="像素分辨率高度", example=1080)
    px_width: float = Field(..., description="像素分辨率宽度", example=1920)
    ram: float = Field(..., description="随机存取存储器RAM(MB)", example=3072)
    sc_h: float = Field(..., description="手机屏幕高度(cm)", example=14)
    sc_w: float = Field(..., description="手机屏幕宽度(cm)", example=7)
    talk_time: float = Field(..., description="一次电池充电最长通话时间", example=15)
    three_g: int = Field(..., description="是否有3G(0/1)", example=1)
    touch_screen: int = Field(..., description="是否有触控屏(0/1)", json_schema_extra={"example": 1})
    wifi: int = Field(..., description="是否能连WiFi(0/1)", json_schema_extra={"example": 1})


class LLMPredictResponse(BaseModel):
    price_class: int = Field(..., description="预测价格档位(0-3)")
    price_label: str = Field(..., description="价格档位中⽂标签")
    price_prob:float=Field(..., description="⼤模型给出的置信度")
    reason: str = Field(..., description="⼤模型给出的估价依据")



class LLMRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    phone_desc: str
    true_label:str
    predict_label: str
    reason: str
    confidence: float
    created_at: datetime

