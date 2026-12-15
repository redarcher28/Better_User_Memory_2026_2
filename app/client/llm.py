"""为对话推理和事实抽取提供同一个 OpenAI 兼容模型，不在导入时连接服务。"""

from contextlib import AsyncExitStack

from langchain_openai import ChatOpenAI

from app.core.settings import Settings


class LLMClient:
    """预先组装基础聊天模型；图和压缩器各自绑定所需的工具或输出格式。"""

    # 未绑定工具的模型，供推理、最终答复及结构化抽取共享。
    chat_model: ChatOpenAI

    def __init__(self, settings: Settings, *, lifespan: AsyncExitStack) -> None:
        """使用指定的模型服务，其连接随 lifespan 释放；构造本身不发送请求。"""
        self.chat_model = ChatOpenAI(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            temperature=settings.temperature,
        )
        lifespan.callback(self.chat_model.root_client.close)
        lifespan.push_async_callback(self.chat_model.root_async_client.close)
