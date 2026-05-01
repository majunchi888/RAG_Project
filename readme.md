维度 你现在的 RAG 这个项目
文本来源 txt / 简单PDF 复杂PDF（含图片、表格）
切分方式 RecursiveCharacterTextSplitter partition_pdf（语义切分）
embedding SentenceTransformer OpenAIEmbeddings
存储 faiss / chromadb FAISS（LangChain封装）
检索 普通向量检索 MultiVectorRetriever
特点 单模态（文本） 多模态（文本+表格+图片）

1.安装或验证版本
python --version
pip --version
初始创建uv

2.创建虚拟环境： uv venv
转到虚拟环境： .\.venv\Scripts\Activate.ps1

3. .env apikey; requirements.txt导入包 uv add -r requirements.txt 安装
