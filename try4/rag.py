from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import DashScopeEmbeddings
# =====================
# 1. 测试数据
# =====================
texts = [
    "LangChain 是一个构建大模型应用的框架",
    "FAISS 是一个向量数据库，用于相似度检索",
    "RAG 是检索增强生成技术"
]

docs = [Document(page_content=t) for t in texts]

# =====================
# 2. embedding（DashScope）
# =====================
embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key="API_KEY"
)

# =====================
# 3. 向量库
# =====================
db = FAISS.from_documents(docs, embeddings)
retriever = db.as_retriever()

# =====================
# 4. LLM
# =====================
llm = ChatOpenAI(
    model="qwen-plus",
    api_key="API_KEY",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    streaming=True
)

# =====================
# 5. RAG函数（关键）
# =====================
def rag_stream(query):
    # 1. 检索（新版API）
    docs = retriever.invoke(query)

    # 2. 拼上下文
    context = "\n\n".join(d.page_content for d in docs)

    # 3. prompt
    prompt = f"""
你是一个知识助手，请根据以下内容回答问题：

{context}

问题：{query}
"""

    # 4. 流式输出（做健壮性处理）
    for chunk in llm.stream(prompt):
        text = getattr(chunk, "content", None)
        if text:
            yield text