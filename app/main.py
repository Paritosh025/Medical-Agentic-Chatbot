import base64 # needed to decode image data
import io # needed to create a file-like object from the decoded image data
import secrets # needed to compare the API token in a secure way to prevent timing attacks
from pathlib import Path # needed to get the root directory of the project
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile # needed to create the FastAPI app and handle file uploads, form data etc
from fastapi.responses import HTMLResponse, Response # needed to return HTML and audio responses
from fastapi.staticfiles import StaticFiles # needed to serve static files such as images, CSS, and JavaScript
from fastapi.middleware.cors import CORSMiddleware # needed to allow cross-origin requests from the frontend to the backend
from pydantic import BaseModel, Field # needed to define the request model for the chat endpoint
from openai import OpenAI # needed to interact with the OpenAI API for chat, vision, and audio services
from uuid import uuid4 # needed to generate unique conversation IDs for persistent state memory
from app.config import settings # needed to get the API keys and other configuration settings from the .env file
from app.agent import graph # needed to invoke the state graph for processing the user's query and generating a response

# Needed to set the SSL certificate file for Windows/Conda/Python environments to avoid SSL certificate issues when making requests to external APIs. 
ROOT=Path(__file__).resolve().parent.parent
app=FastAPI(title='Medical Agent Educational API',version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=settings.allowed_origins.split(','),allow_credentials=False,allow_methods=['GET','POST'],allow_headers=['Authorization','Content-Type'])
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')


# This class defines the request model for the chat endpoint. It includes the following fields:
# - message: The user's question or message to the chatbot. It must be a string with a minimum length of 1 and a maximum length of 4000 characters.
# - history: A list of previous messages in the conversation, where each message is a dictionary containing 'role' and content keys
# - image_data: An optional string containing base64-encoded image data. If provided, 
class ChatRequest(BaseModel):
    message: str = Field(min_length=1,max_length=4000)
    history: list[dict[str,str]] = Field(default_factory=list,max_length=10)
    image_data: str | None = None

# User will authenticate using API token in the Authorization header. Just for security.
def auth(authorization: str | None):
    if settings.api_token and not secrets.compare_digest(authorization or '',f'Bearer {settings.api_token}'):
        raise HTTPException(status_code=401,detail='Invalid API token')


# This function inspects the provided image data, which is expected to be a base64-encoded string. It first checks if the data is empty and returns an empty string if so. It then attempts to decode the image data and validate its MIME type (only JPEG, PNG, and WebP are supported) and size (must be under 5MB). If the image is valid, it uses the OpenAI API to generate a description of the image, focusing on objectively visible medical-relevant features without making any diagnoses or assertions about the presence or absence of illness. The description is returned as a string.
def inspect_image(data):
    if not data:
        return ''
    try:
        header,payload=data.split(',',1)
        mime=header.split(';')[0].split(':')[1]
        raw=base64.b64decode(payload,validate=True)
        if mime not in ('image/jpeg','image/png','image/webp') or len(raw)>5_000_000:
            raise ValueError('Only JPEG/PNG/WebP under 5MB supported')
    except (ValueError,IndexError) as exc:
        raise HTTPException(status_code=400,detail=f'Invalid image: {exc}')
    client=OpenAI(api_key=settings.openai_api_key,timeout=45)
    result=client.chat.completions.create(model=settings.openai_vision_model,messages=[{'role':'user','content':[{'type':'text','text':'Describe only objectively visible medical-relevant features. Do not diagnose, estimate severity, or assert absence of illness. If image unclear, say so.'},{'type':'image_url','image_url':{'url':data}}]}],max_tokens=300)
    return result.choices[0].message.content or ''


# This function serves the home page of the application. It returns the contents of the 'index.html' file located in the 'templates' directory as an HTML response. 
@app.get('/',response_class=HTMLResponse)
def home():
    return (ROOT/'templates'/'index.html').read_text(encoding='utf-8')

# This endpoint provides a health check for the API. It returns a JSON response indicating the status of the API ('ok'), whether the OpenAI and Pinecone API keys are configured, and whether the Tavily API key is configured. This can be used to verify that the necessary API keys are set in the environment variables and that the API is operational.
@app.get('/api/health')
def health():
    return {'status':'ok','configured':bool(settings.openai_api_key and settings.pinecone_api_key),'tavily':bool(settings.tavily_api_key)}


# This endpoint handles chat requests from the user. It accepts a POST request with a JSON payload containing the user's message, conversation history, and optional image data. The endpoint first authenticates the request using the provided API token. It then checks if the OpenAI and Pinecone API keys are set in the environment variables. If not, it raises an HTTP 503 error. The conversation history is filtered to include only valid messages (user or assistant) and limited to the last 10 messages. A unique conversation ID is generated or reused for persistent state memory. The image data is inspected to generate a description of any medical-relevant features. The state graph is invoked with the user's question, history, image description, and other relevant information. The response includes the generated answer, sources from the knowledge base and web search results, tools used in generating the answer, and the conversation ID for future reference.
@app.post('/api/chat')
def chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(default=None, alias='X-Conversation-ID')
):
    auth(authorization)

    if not settings.openai_api_key or not settings.pinecone_api_key:
        raise HTTPException(503,'Set OPENAI_API_KEY and PINECONE_API_KEY in .env')

    history=[x for x in payload.history if x.get('role') in ('user','assistant') and isinstance(x.get('content'),str)][:10]

    # SQLite persistent memory: reuse the same conversation thread
    thread_id = conversation_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        observation=inspect_image(payload.image_data)

        state=graph.invoke(
            {
                'question':payload.message,
                'history':history,
                'image_description':observation,
                'kb':[],
                'web':[],
                'answer':'',
                'route':''
            },
            config=config
        )

        return {
            'answer':state['answer'],
            'sources': [{'type':'pdf','page':x['page'],'score':x['score']} for x in state['kb']]+[{'type':'web','url':x['url'],'title':x['title']} for x in state['web']],
            'tools': ['pinecone']+(['tavily'] if state['route']=='web' and settings.tavily_api_key else [])+(['vision'] if observation else []),
            'conversation_id':thread_id
        }

    except HTTPException:
        raise
    except Exception as exc:
        print('Chat error:',repr(exc),flush=True)
        raise HTTPException(502,'AI service failed. Check server logs, credentials, Pinecone index, and connectivity.')

# This endpoint handles audio transcription requests. It accepts a POST request with an audio file upload and an optional authorization header. The endpoint first authenticates the request using the provided API token. It then reads the uploaded audio file, ensuring that it does not exceed 10 MB in size. If the file is valid, it uses the OpenAI API to transcribe the audio using the Whisper model. The transcribed text is returned in a JSON response. If any errors occur during the transcription process, an appropriate HTTP error response is raised.
@app.post('/api/transcribe')
async def transcribe(file:UploadFile=File(...),authorization:str|None=Header(default=None)):
    auth(authorization)
    data=await file.read(10_000_001)
    if len(data)>10_000_000:
        raise HTTPException(413,'Audio exceeds 10 MB')
    audio=io.BytesIO(data); audio.name='voice.webm'
    try:
        result=OpenAI(api_key=settings.openai_api_key).audio.transcriptions.create(model='whisper-1',file=audio)
        return {'text':result.text}
    except Exception:
        raise HTTPException(502,'Speech transcription unavailable')


# This endpoint handles text-to-speech requests. It accepts a POST request with a JSON payload containing the text to be converted to speech and an optional authorization header. The endpoint first authenticates the request using the provided API token. It then checks if the text is provided and does not exceed 3000 characters. If the text is valid, it uses the OpenAI API to generate speech using the TTS model. The generated audio is returned as an MPEG audio response. If any errors occur during the speech synthesis process, an appropriate HTTP error response is raised.
@app.post('/api/speak')
def speak(payload:dict,authorization:str|None=Header(default=None)):
    auth(authorization)
    text=str(payload.get('text',''))[:3000]
    if not text:
        raise HTTPException(400,'Missing text')
    try:
        speech=OpenAI(api_key=settings.openai_api_key).audio.speech.create(model='tts-1',voice='alloy',input=text) # model = 'tts-1'
        return Response(content=speech.content,media_type='audio/mpeg')
    except Exception:
        raise HTTPException(502,'Speech synthesis unavailable')