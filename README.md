This a practice code which implements streamlit based RAG, Vector DB based Hybrid Search and using ranking algos it ranks the search.

Vector similarity search engine used is _Qudrant DB_ storing in RAM (_in-memory_)
LLM model used is "_mistralai/Mistral-7B-Instruct-v0.2_"
Embedding Model is "_all-MiniLM-L6-v2_"
Rerank encoder is "_cross-encoder/ms-marco-MiniLM-L-6-v2_"

Steps to execute:

1. Clone the repo : **git clone https://github.com/kpant-aziro/Hybrid_Search.git**
2. Install requirements : **pip install -r requirements.txt**
3. As per the LLM model store the token in **.env** like **HF_TOKEN=<TOKEN>**
4. Run the streamlit file : **streamlit run production_ready_rag_streamlit_ui.py** 
