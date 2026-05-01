import os
import uuid                     # 生成唯一ID
from dotenv import load_dotenv  # 加载 .env 文件中的环境变量
import io                       # 内存中的字节流操作
from PIL import Image           # 图片处理
import base64                   # 图片编解码

from unstructured.partition.pdf import partition_pdf   # PDF 解析
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableLambda
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage
from langchain_community.embeddings import DashScopeEmbeddings

load_dotenv()   # 加载 DEEPSEEK_API_KEY 等环境变量

llm = ChatOpenAI(
        model="qwen3-vl-plus",           # 推荐：效果好；更快更便宜可换 qwen3-vl-flash
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=os.getenv("ALIYUN_API_KEY"),
        temperature=0.01,
        max_tokens=2048,
        streaming=True
)

#原始 base64 → 解码为字节 → PIL 打开 → 转 RGB → 保存为 PNG → 重新编码为 base64

def normalize_image_b64(image_b64):
    """
    目的：将各种格式的 base64 图片统一转换为 PNG 格式
    为什么需要？因为 PDF 中提取的图片可能是 JPEG、BMP、TIFF 等各种格式，
    而 OpenAI API 需要统一的格式
    """
    if not image_b64:
      return None
    try:  
       # bese64把图片解码成二进制
       img_bytes = base64.b64decode(image_b64)
       # PIL的Image 把io.BytesIO二进制包装成虚拟文件打开，并转化成"RGB"格式
       #  RGB= 统一图片格式，去掉透明层，兼容所有大模型，防止报错！
       img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
       # 创建虚拟文件
       buf = io.BytesIO()
       # 保存为PNG  img = Image.open(...) → 得到【图片对象】 
       # img.save(哪里，格式) → 图片自带的保存方法到内存缓冲区
       img.save(buf, format = "PNG")
       # 重新编码为标准base64
       return base64.b64encode(buf.getvalue()).decode("utf-8")
    except:
      return None   
  
   #type(el) 会输出：<class 'unstructured.documents.elements.Image'>

def build_multimodel_rag(pdf_path):
   # ===== 第一阶段：PDF 解析 =====
    chunks = partition_pdf(
      filename = pdf_path,
      strategy = "hi_res",                        # 高精度解析策略（使用 OCR + 布局检测）
      infer_table_structure = True,               # 识别表格并转换为 HTML
      extract_image_block_types = ["Image"],      # 提取图片
      extract_image_block_to_payload = True,      # 图片不保存为文件，而是编码为 base64 字符串
      chunking_strategy = "by_title",                # 按标题分块
      max_characters = 10000,                     # 每块最大字符数
      combine_text_under_n_chars = 2000,          # 太短的块合并
      new_after_n_chars = 6000,                   # 超过6000字符时尝试分割
      # ocr_languages = ["chi_sim", "eng"],
      # tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )
    texts, tables, images = [], [], []
   
#  CompositeElement（复合文本块）
#    ├── text：文本内容
#    └── metadata
#         ├── orig_elements：[子元素1，子元素2，子元素3...]
#         ├── page_number：页码
#         └── filename：文件名

# ImageElement（图片元素）
#    └── metadata
#         └── image_base64：图片base64

# TableElement（表格元素）
#    └── metadata
#         └── text_as_html：表格HTML

    for chunk in chunks:
        # CompositeElement = 文本块（可能包含图片子元素）
        if "CompositeElement" in str(type(chunk)):
          texts.append(chunk)
          # 检查文本块内是否嵌套了图片
          for el in chunk.metadata.orig_elements:
              if "Image" in str(type(el)):
                  images.append(el.metadata.image_base64)
     
        if "Table" in str(type(chunk)):
             tables.append(chunk)    
     
   # ---- Summaries ----
 
   # 创建摘要 prompt
    summary_prompt = ChatPromptTemplate.from_template(
       "请用简洁清晰的中文总结以下内容，保留关键信息、数据和结论:\n{element}"
    )
 
   # 构建摘要链：输入 → prompt → LLM → 解析为字符串
    summary_chain = (
           {"element": lambda x: x}    #把传进来的内容，原封不动地放进 element 这个变量里！
           | summary_prompt
           | llm
           | StrOutputParser()          # 提取字符串结果
       )
   
   # 批量生成文本摘要
    text_summaries = summary_chain.batch(texts)  #invoke = 一次处理 1 个
   # batch = 一次处理 一列表（多个）
   # 注意：texts 是 CompositeElement 对象，传入 lambda 后会自动转为字符串
 
   # 批量生成表格摘要 (使用HTML格式)
    tables_html = [t.metadata.text_as_html for t in tables]   
    table_summaries = summary_chain.batch(tables_html)
 
   # ---Image Summary--- PDF中的图片 → base64 → 标准化为PNG → 发送给llm → 获述  
   # 标准化所有图片
    normalized_images = []
    for img in images:
       norm = normalize_image_b64(img)
       if norm:
           normalized_images.append(norm)
 
   # 构建多模态prompt
    image_prompt = ChatPromptTemplate.from_messages([
       # user = 我向AI提问的内容
       ("user",[
          # 第一步：发文字指令 → 让模型描述图片
          {"type": "text", "text": "请用中文详细描述这张图片的内容，特别是与文档相关的文字、图表、数据、结构和关键信息："},
          # 第二步：发图片（base64格式）→ 让模型看图理解
          {"type": "image_url", "image_url": {"url": "data:image/png;base64,{image}"}}
       ])
    ] )    
 
   # 图片描述链
    image_chain = image_prompt | llm | StrOutputParser()
 
   # 批量生成图片描述
    image_summaries = image_chain.batch([{"image": img} for img in normalized_images])
 
   # ---构建向量库---
   # 创建embedding模型
    embedding = OpenAIEmbeddings(
    model="text-embedding-v3",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=os.getenv("ALIYUN_API_KEY"),
    chunk_size=8,                    # 非常重要，防止一次请求太多文本
    check_embedding_ctx_length=False,
   )
   # 准备文档和存储
    summary_docs = []
    store = InMemoryStore()
 
   # 合并所有摘要和原始内容
    all_summaries = text_summaries + table_summaries + image_summaries
    all_original = texts + tables_html + normalized_images 
 
   # 为每个文档生成唯一ID
    ids = [str(uuid.uuid4()) for _ in all_summaries]
 
   # 创建摘要文档（带 doc_id元数据）
    for i, summary in enumerate(all_summaries):
     summary_docs.append(Document(
         page_content = summary,  # 摘要内容
         metadata = {
             "doc_id": ids[i],    # 关联 ID
         }
     ))
    print(f"成功创建 {len(summary_docs)} 个文档用于向量库")

    if not summary_docs:
      raise ValueError("没有成功提取到任何文档内容！请检查图片提取逻辑。")


   # 将摘要存储到FAISS向量库
    vectorstore = FAISS.from_documents(summary_docs, embedding)
 
   # 将原始内容存入InMemoryStore
    store.mset(list(zip(ids, all_original)))  #zip返回的是一个 迭代器 ,mset需要list
   # 等价于：store[id_0] = texts[0], store[id_1] = texts[1], ...
 
   # 创建多向量检索器
    retriever = MultiVectorRetriever(
       vectorstore = vectorstore,   # 向量库：存【摘要】 用摘要检索
       docstore = store,            # 文档库：存【完整原文】 返回原始内容
       id_key = "doc_id",           # 关联键：通过 doc_id 把【摘要 ↔ 原文】绑在一起
       )
 
# MultiVectorRetriever 工作时，会先通过「摘要」在 vectorstore 里检索，找到匹配的摘要文档 → 从摘要的 metadata["doc_id"] 里拿到 id → 用这个 id 去 store 里查对应的「键值对」（id 是键）→ 直接取出对应的原文 / 图片。

   # ---- RAG Chain ----
    def parse_docs(docs):
      """
      将检索到的原始内容分为文本和图片
      """
      images_b64, texts = [], []
      for d in docs:
        try:
          base64.b64decode(d)    # 尝试 base64 解码
          images_b64.append(d)   # 成功 → 是图片
        except:
          texts.append(d)        # 失败 → 是文本/HTML
      return {"images": images_b64, "texts": texts}
   
   #构建多模态 Prompt
    def build_prompt(inputs):
       """
       根据检索到的上下文（文本加图片）构建 Prompt
       """
       context = inputs["context"]    # {"images": [...], "texts": [...]}
       question = inputs["question"]  # 用户问题

       #拼接所有上下文
       combined_text = ""
       for t in context.get("texts", []):
         if isinstance(t, str):
             combined_text += t + "\n\n"
         elif hasattr(t, "page_content"):
             combined_text += t.page_content + "\n\n"
         elif hasattr(t, "text"):
             combined_text += t.text + "\n\n" # 或 t.page_content
 
       #构建消息内容（文本+图片）
       content = [{
           "type": "text",
           "text": f"请仅基于以下上下文回答问题，不要编造信息。\n\n上下文{combined_text}\n\n问题: {question}"
       }]   
 
       #添加图片
       for img in context["images"]:
         content.append({
           "type": "image_url",
           "image_url": {"url": f"data:image/png;base64,{img}"},
         })

 
       return ChatPromptTemplate.from_messages([("user", content)])
       #[("user", content)] 模板内部自动变成： [{"role": "user", "content": content}]
    
    # Query Rewrite Prompt
    rewrite_prompt = ChatPromptTemplate.from_template("Rewrite the question to be more precise and suitable for retrieval:\n{question}")

    rewrite_chain = (
        rewrite_prompt | llm | StrOutputParser()
    )

     #最终RAG链
    rag_chain = {
        # 第一步：准备两个输入变量
         "context": retriever | RunnableLambda(parse_docs),  # 1. 检索 → 解析成干净文本
         "question": rewrite_chain,                 # 2. 原封不动传用户问题
                                     #RunnablePassthrough()  占位：等会儿数据来了直接放这里 
     # 第二步：把上面的 context + question 组合起来
     } | RunnablePassthrough().assign( 
     #RunnablePassthrough(),把前面传过来的所有东西，原封不动带着！
         # 新增一个字段叫 answer，值为：
         answer=(
             RunnableLambda(build_prompt)    # 1. 组装提示词（文字+图片/上下文）build_prompt(context="...", question="...")
             | llm            # 2. 调 用llm生成回答
             | StrOutputParser()            # 3. 只提取回答的文字内容
         )
     )
    return rag_chain

"""最终输出长这样:
{
    "context": "PDF里找到的相关内容...",
    "question": "用户的问题是什么？",
    "answer": "GPT生成的最终回答..."
}"""