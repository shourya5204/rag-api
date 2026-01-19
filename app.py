from fastapi import FastAPI
import chromadb
import ollama
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
MODEL_NAME = os.getenv("MODEL_NAME","tinyllama")
logging.info(f"Using model: {MODEL_NAME}")

app = FastAPI()
chroma = chromadb.PersistentClient(path="./db")
collection = chroma.get_or_create_collection("docs")
ollama_client = ollama.Client(host="http://host.docker.internal:11434")

@app.post("/query")
def query(q: str):
    results = collection.query(query_texts=[q], n_results=1)
    context = results["documents"][0][0] if results["documents"] else ""

    answer = ollama_client.generate(
        model=MODEL_NAME,
        prompt=f"Context:\n{context}\n\nQuestion: {q}\n\nAnswer clearly and concisely:"
    )
    logging.info(f"/query asked: {q}")
    return {"answer": answer["response"]}

@app.post("/add")
def add_context(text: str):
    try:
        import uuid
        doc_id = str(uuid.uuid4())
        #adding to chroma DB
        collection.add(documents=[text] , ids=[doc_id])
        logging.info(f"/add recieved new text (id will be generated :{doc_id})")
        return{
            "status":"sucess",
            "message":"Document added in chroma collection",
            "id":doc_id
        }
    except Exception as e:
        return{
            "status":"error",
            "message":str(e)
        }

@app.get("/health")
def health():
    return{"status":"ok"}