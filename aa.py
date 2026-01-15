from __future__ import annotations
from functools import lru_cache
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import sys
import os

# 临时设置环境变量指定模型（避免需要完整的settings配置）
os.environ["HF_HOME"] = "./cache"  # 设置缓存目录


# 模拟 settings 配置
class MockSettings:
    audio_rerank_model = "BAAI/bge-reranker-v2-m3"  # 选择一个较小较快的模型
    audio_rerank_batch_size = 16
    audio_rerank_max_len = 512


# 临时替换
import sys

sys.modules['app'] = type(sys)('app')
sys.modules['app.config'] = type(sys)('app.config')
sys.modules['app.config'].settings = MockSettings()

# 重新导入，使用 mock settings
from app.config import settings


@lru_cache(maxsize=1)
def _load_reranker():
    model_name = settings.audio_rerank_model
    print(f"正在加载模型: {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    print("模型加载完成")
    return tok, model


def rerank_scores(query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []

    tok, model = _load_reranker()

    bs = int(getattr(settings, "audio_rerank_batch_size", 16))
    out: list[float] = []

    with torch.no_grad():
        for i in range(0, len(texts), bs):
            chunk = texts[i: i + bs]
            enc = tok(
                [query] * len(chunk),
                chunk,
                padding=True,
                truncation=True,
                max_length=int(getattr(settings, "audio_rerank_max_len", 512)),
                return_tensors="pt",
            )
            logits = model(**enc).logits

            if logits.dim() == 2 and logits.size(-1) >= 1:
                s = logits[:, 0]
            else:
                s = logits.view(-1)

            out.extend([float(x) for x in s.cpu().tolist()])

    return out


if __name__ == "__main__":
    # 测试数据
    texts = [
        "张三是律师",
        "王五是厨师",
        "李四是总裁",
    ]

    query = "谁是律师"

    print("=" * 50)
    print(f"查询: {query}")
    print("候选文本:")
    for i, t in enumerate(texts):
        print(f"  {i + 1}. {t}")

    print("\n开始重排序...")
    try:
        scores = rerank_scores(query, texts)
        print("\n重排序分数:")
        for i, (text, score) in enumerate(zip(texts, scores)):
            print(f"  {i + 1}. {text} -> 分数: {score:.4f}")
    except Exception as e:
        print(f"运行出错: {e}")
        print("\n可能的原因:")
        print("1. 网络问题导致模型下载失败")
        print("2. 内存不足")
        print("3. 没有安装必要的依赖库")
        print("\n解决方案:")
        print("1. 检查网络连接")
        print("2. 安装依赖: pip install torch transformers")
        print("3. 使用更小的模型，如: 'BAAI/bge-reranker-v2-m3'")