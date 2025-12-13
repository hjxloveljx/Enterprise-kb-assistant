from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseModel):
    base_url: str = "http://api.deepseek.com/v1"
    openai_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    model_name: str = os.getenv("MODEL_NAME", "deepseek-chat")
    chroma_dir: str = os.getenv("CHROMA_DIR", "./data/chroma")
    chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))
    collection_name: str = os.getenv("COLLECTION_NAME", "knowledge_base")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
# 参数调优建议
# 不同场景的推荐值
# 场景	    chunk_size	chunk_overlap	     原因
# 技术文档	500-800	    80-150	       代码、配置需要保持完整
# 法律合同	1000-1500	150-200	       条款需要完整上下文
# 聊天记录	300-500	    50-100	       对话较短
# 学术论文	800-1200	120-180	       保持段落完整
# 新闻文章	600-900	    100-150	       平衡信息完整性和检索精度
settings = Settings()