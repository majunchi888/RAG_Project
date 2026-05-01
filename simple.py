import os
import uuid
from dotenv import load_dotenv
import io
from PIL import Image
import base64

from unstructured.partition.pdf import partition_pdf
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableLambda
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from sentence_transformers import SentenceTransformer
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

llm = ChatOpenAI(
    model="deepseek-chat",  # 固定写死这个
    api_key=os.getenv("DEEPSEEK_API_KEY"),  # "DEEPSEEK_API_KEY",
    base_url="https://api.deepseek.com/v1",
    temperature=0.7,
)

def normalize_image_b64(image_b64):
  if not image_b64:
    return None
  try:  
     # bese64把图片解码成二进制
     img_bytes = base64.b64decode(image_b64)
     # PIL的Image 把io.BytesIO二进制包装成虚拟文件打开，并转化成"RGB"格式
     img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
     # 创建虚拟文件
     buf = io.BytesIO()
     # 保存为PNG  img = Image.open(...) → 得到【图片对象】 
     # img.save(哪里，格式) → 图片自带的保存方法
     img.save(buf, format = "PNG")
     # 重新编码为标准base64
     return base64.b64encode(buf.getvalue()).decode("utf-8")
  except:
    return None   

def simple_summarizer(text):
  return llm.invoke(f"Summarize the following text:\n{text}").content
  
class PDFMultiModalRAG:
  def __init__(self):
    
    # self.embedding_model = SentenceTransformer("shibing624/text2vec-base-chinese")
    self.embedding = HuggingFaceEmbeddings(
     model_name="shibing624/text2vec-base-chinese"
    )

    self.docstore = InMemoryStore()
    self.vectorstore = None
    self.retriever = None

  def load_pdf(self, pdf_path):
    chunks = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
        chunk_strategy="by_title",
        ocr_languages=["chi_sim", "eng"],
        tesseract_path=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        )  
    texts , images = [], []

      # 文本
    for chunk in chunks:
      if hasattr(chunk, "text") and chunk.text:
         texts.append(chunk.text)

      orig_elements = getattr(chunk.metadata, "orig_elements", None)

      if orig_elements:
          for el in orig_elements:
              if "Image" in str(type(el)):
                  if hasattr(el, "image_base64") and el.image_base64:
                      images.append(el.image_base64)
      print("===== TEXT PREVIEW =====")
      for t in texts[:5]:
        print(t[:200])                
      return texts, images

  def build_index(self, texts, images):
    summary_docs = []

    if not texts and not images:
      print("⚠️ 没有任何内容")
      return
    # 文本
    for text in texts:
      doc_id = str(uuid.uuid4())
      summary = simple_summarizer(text)     

      summary_docs.append(Document(
          page_content = summary,
          metadata = {
              "doc_id": doc_id,
          }
      ))       
      self.docstore.mset([(doc_id, text)])    
    # 图片
    for image in images:
      norm = normalize_image_b64(image)
      if not norm:
        continue
      doc_id = str(uuid.uuid4())

      summary_docs.append(Document(
          page_content = "这是一张图片来自PDF文件",
          metadata = {
              "doc_id": doc_id,
          }
      )) 
      self.docstore.mset([(doc_id, norm)])

    # 向量库
    self.vectorstore = FAISS.from_documents(
        documents = summary_docs,
        embedding = self.embedding
    )  
    self.retriever = MultiVectorRetriever(
      vectorstore = self.vectorstore,
      docstore = self.docstore,
      id_key = "doc_id",
    )
  def query(self, query):
    docs = self.retriever.invoke(query) 

    texts = []
    imgs = []
    for doc in docs:
      try:
        base64.b64decode(doc.page_content)
        imgs.append(doc)
      except:
        texts.append(doc)
    return texts, imgs

  def ask(self, query):
    if self.retriever is None:
        return "⚠️ 向量库为空，请先检查 PDF 是否成功解析（texts 为空）"
    docs = self.retriever.invoke(query)
    texts = []
    images = []
    # 分离文本和图片
    for doc in docs:
      try:
        base64.b64decode(doc)
        images.append(doc)
      except:
        texts.append(doc)

    # 拼context
    conbined_text = "\n".join(texts)
    content = [{
        "type": "text",
        "text": f"Answer the question ONLY using the context below:\n\n{conbined_text}\n\nQuestion: {query}"
    }]      
    # 加图片
    for image in images:
      content.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{image.page_content}"},
      })
    # llm
    response = llm.invoke([{"role": "user", "content": content}])

    return response.content
      
        
rag = PDFMultiModalRAG()
texts, images =rag.load_pdf("CET6.pdf")
rag.build_index(texts, images)
question = "总结PDF文件的关键词"
answer = rag.ask(question)
print("\nAnswer:\n",answer)


# ❌ 没做的（后面再加）
# ❌ LLM总结（现在是截断）
# ❌ 真正图像理解
# ❌ table处理
# ❌ prompt工程   