from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from rag import rag_stream

app = FastAPI()

@app.get("/chat")
def chat(query: str):

    def event_stream():
        try:
            for chunk in rag_stream(query):
                if chunk:
                    yield f"data: {chunk}\n\n"
        except Exception as e:
            yield f"data: error: {str(e)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")