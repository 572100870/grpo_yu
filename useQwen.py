# useQwen.py
import os, json
from openai import OpenAI

API_KEY  = os.getenv("API_KEY", "")
BASE_URL = os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

if not API_KEY:
    raise SystemExit("请先 export API_KEY=你的百炼APIKey")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM = "你是地学与统计方法专家。只输出简洁回答。"
USER   = "请生成1条关于黄土高原水土流失的可检验科学假说。"

resp = client.chat.completions.create(
    model="qwen-plus-2025-09-11",
    messages=[{"role": "system", "content": SYSTEM},
              {"role": "user",   "content": USER}],
    temperature=0.7
)

text = resp.choices[0].message.content
print(text)
