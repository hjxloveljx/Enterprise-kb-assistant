from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseModel):
    base_url: str = "https://api.deepseek.com/v1"
    openai_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    model_name: str = os.getenv("MODEL_NAME", "deepseek-chat")
    chroma_dir: str = os.getenv("CHROMA_DIR", "./data/chroma")
    chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))
    collection_name: str = os.getenv("COLLECTION_NAME", "knowledge_base")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    audio_collection_name: str = os.getenv("AUDIO_COLLECTION_NAME", "audio_base")
    celery_broker_url: str = os.getenv("CELERY_BROKER_URL", "amqp://hjx:123456@127.0.0.1:5672/%2F")  # ⚠️改自己的用户名和密码
    celery_audio_queue: str = "audio"  # 消息队列的名字

    audio_dir: str = "data/audio"
    audio_wav_dir: str = "data/audio_wav"
    audio_clip_dir: str = "data/audio_clips"

    es_url: str = os.getenv("ES_URL", "http://127.0.0.1:9200")
    es_audio_index: str = os.getenv("ES_AUDIO_INDEX", "audio_segments_v1")

    audio_hybrid_top_v: int = int(os.getenv("AUDIO_HYBRID_TOP_V", "50"))
    audio_hybrid_top_b: int = int(os.getenv("AUDIO_HYBRID_TOP_B", "50"))
    audio_hybrid_top_n_rerank: int = int(os.getenv("AUDIO_HYBRID_TOP_N_RERANK", "30"))
    audio_rrf_k0: int = int(os.getenv("AUDIO_RRF_K0", "60"))

    audio_rerank_model: str = os.getenv("AUDIO_RERANK_MODEL", "BAAI/bge-reranker-base")
    audio_rerank_batch_size: int = int(os.getenv("AUDIO_RERANK_BATCH_SIZE", "16"))
    audio_rerank_max_len: int = int(os.getenv("AUDIO_RERANK_MAX_LEN", "512"))
    audio_rerank_min_score: float = float(os.getenv("AUDIO_RERANK_MIN_SCORE", "-1e9"))

    es_url: str = os.getenv("ES_URL", "http://127.0.0.1:9200")
    es_audio_index: str = os.getenv("ES_AUDIO_INDEX", "audio_segments_v1")

    audio_hybrid_top_v: int = int(os.getenv("AUDIO_HYBRID_TOP_V", "50"))
    audio_hybrid_top_b: int = int(os.getenv("AUDIO_HYBRID_TOP_B", "50"))
    audio_hybrid_top_n_rerank: int = int(os.getenv("AUDIO_HYBRID_TOP_N_RERANK", "30"))
    audio_rrf_k0: int = int(os.getenv("AUDIO_RRF_K0", "60"))

    audio_rerank_model: str = os.getenv("AUDIO_RERANK_MODEL", "BAAI/bge-reranker-base")
    audio_rerank_batch_size: int = int(os.getenv("AUDIO_RERANK_BATCH_SIZE", "16"))
    audio_rerank_max_len: int = int(os.getenv("AUDIO_RERANK_MAX_LEN", "512"))
    audio_rerank_min_score: float = float(os.getenv("AUDIO_RERANK_MIN_SCORE", "-1e9"))


# 参数调优建议
# 不同场景的推荐值
# 场景	    chunk_size	chunk_overlap	     原因
# 技术文档	500-800	    80-150	       代码、配置需要保持完整
# 法律合同	1000-1500	150-200	       条款需要完整上下文
# 聊天记录	300-500	    50-100	       对话较短
# 学术论文	800-1200	120-180	       保持段落完整
# 新闻文章	600-900	    100-150	       平衡信息完整性和检索精度
settings = Settings()