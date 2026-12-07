import json

import pandas as pd
from openai import OpenAI
from sklearn.model_selection import train_test_split

PRICE_LABELS = {0:"百元机",1:"千元机",2:"中端机",3:"高端旗舰"}

class DeepseekPredictor:
    def __init__(self, csv_file:str,api_key:str,sample_ratio:float=0.2):
        self.client = OpenAI(
            api_key=api_key,
            base_url='https://api.deepseek.com',
        )

        df = pd.read_csv(csv_file)
        example_df,_ = train_test_split(
            df,
            test_size=sample_ratio,
            random_state=42,
            stratify=df["price_range"]
        )
        example_csv = example_df.to_csv(index=False)

        self.system_prompt = f"""
【任务】       
你是转转回收的专业二手手机定价分类的专家，任务：根据手机的20项硬件参数，预测它的价格区间，价格档位映射：
0 → 百元机
1 → 千元机
2 → 中端机
3 → 高端旗舰

【参考样本】
一共 {len(example_df)} 条历史成交样本，CSV 格式，包含各项硬件参数，price_range 是样本真实档位。
{example_csv}

【约束要求，必须遵守】
1. 归纳样本中硬件配置和价格档位的关联规律，优先参考 ram、battery_power、px_width、px_height 等关键特征；
2. 推理要综合全部参数，避免仅凭单个硬件指标判定；
3. price_range 返回 0、1、2、3 四个整数；
4. reason 控制在一句话，简洁说明判断的核心理由；
5. 严格以JSON输出
6. confidence 是模型自评置信度，范围为 0~1。

输出模板：
{{
    "price_range": 0~3之间的整数,
    "reason": "控制在一句话，简洁说明判断的核心理由",
    "confidence":"最高类别概率，范围 0~1"
}}

"""
    def predict(self,phone_features:dict)->dict:
        phone_json = json.dumps(phone_features,ensure_ascii=False)
        user_prompt = f"请评估手机的价格档位:\n{phone_json}"

        response = self.client.chat.completions.create(
            model= "deepseek-flash",
            messages= [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            extra_body={"enable_thinking": True},
        )
        result = json.loads(response.choices[0].message.content)
        pred_class = result["price_range"]
        pred_prob = result["confidence"]
        reason = result["reason"]

        return{
            "price_class": pred_class,
            "price_label": PRICE_LABELS[pred_class],
            "price_prob": pred_prob,
            "reason": reason
        }