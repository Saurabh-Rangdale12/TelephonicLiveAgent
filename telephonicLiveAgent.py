import numpy as np
import os
import asyncio
import json
import base64
import logging
import traceback
from dotenv import load_dotenv
import time

# --- Necessary imports for the new tools ---
from google.cloud import firestore


# --- Configuration for your Gemini Live API call ---
live_config = {
    "audio_config": {
        "sample_rate_hertz": 16000
    },
    "turn_config": {
        "turn_coverage": "TURN_INCLUDES_ALL_INPUT"
    }
}

load_dotenv()

PROJECT_ID = "sadproject2025"
LOCATION = "us-central1"

os.environ.setdefault("GOOGLE_CLOUD_PROJECT", PROJECT_ID)
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", LOCATION)
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "True")

import websockets
import vertexai
from google.adk.agents import Agent, LiveRequestQueue
from google.adk.runners import Runner
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
from googlesearch import search
from google.genai.types import TurnCoverage, StartSensitivity, EndSensitivity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

try:
    vertexai.init(project=PROJECT_ID, location=LOCATION)
    logger.info(f"Vertex AI initialized for project '{PROJECT_ID}' in '{LOCATION}'")
except Exception as e:
    logger.critical(f"FATAL: Vertex AI init failed: {e}")
    raise

MODEL_NAME = "gemini-2.0-flash-live-preview-04-09"
VOICE_NAME = "Puck"
SEND_SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.01  # Normalized RMS threshold
SILENCE_DURATION_SECONDS = 30

SYSTEM_INSTRUCTION = """
You are a bot called Jarvis. You search the user query on google and give them what you found on google.
"""

def calculate_rms(audio_chunk):
    samples = np.frombuffer(audio_chunk, dtype=np.int16)
    if len(samples) == 0:
        return 0
    rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2)) / 32768
    return rms

# ==============================================================================
# TOOLS DEFINITION
# ==============================================================================

# --- Existing Tool ---
def google_search_tool(query: str):
    try:
        results = list(search(query, num_results=5))
    except Exception as e:
        logger.error(f"Google search failed: {e}")
        return ["Error performing search."]
    return results

# --- ADDED TOOL 1: FAQ Lookup ---
# A generic knowledge base for the FAQ tool
FAQS = {
    "return_policy": "Our standard return policy allows for returns of unopened items within 30 days of delivery for a full refund.",
    "address_change": "Unfortunately, the delivery address cannot be changed once an order has been shipped. We recommend contacting the courier directly once you have the tracking number.",
    "payment_options": "We accept all major credit and debit cards, as well as direct bank transfers for payment."
}

def lookup_faq(topic: str) -> str:
    """
    Looks up answers to general company policies and frequently asked questions.
    Use this for non-order-specific questions like 'return policy', 'payment options', or 'address change'.
    """
    logger.info(f"TOOL: Running lookup_faq for topic: {topic}")
    normalized_topic = topic.lower().replace(" ", "_")
    for key, answer in FAQS.items():
        if normalized_topic in key:
            return answer
    return "I'm sorry, I couldn't find any information on that topic. How else can I assist you?"


# --- ADDED TOOL 2: Firestore Database Lookup ---
def get_customer_order_details(phone_number: str) -> str:
    """
    Looks up specific order details for a customer using their phone number from Firestore.
    Use this tool when the customer asks for details about their specific order.
    Returns a JSON string with the order data or an error message if not found.
    """
    logger.info(f"TOOL: Querying Firestore for phone number: {phone_number}")
    try:
        db = firestore.Client(database="telephonic-live-agent")
        # IMPORTANT: This collection name MUST match the collection your /upload endpoint uses.
        collection_name = "customer_orders"
        
        # This query looks for a document where the 'to_phone' field matches the number.
        docs_stream = db.collection(collection_name).where(
            field_path='to_phone', 
            op_string='==', 
            value=phone_number
        ).limit(1).stream()
        
        document = next(docs_stream, None)
        
        if document:
            logger.info(f"Found document for {phone_number} with ID: {document.id}")
            order_data = document.to_dict()
            return json.dumps(order_data)
        else:
            logger.warning(f"No document found for phone number: {phone_number}")
            return json.dumps({"error": "I'm sorry, I was unable to find any order details for that phone number."})
    except Exception as e:
        logger.error(f"Firestore query failed: {e}", exc_info=True)
        return json.dumps({"error": "I'm sorry, I'm having trouble accessing the order database right now."})

# ==============================================================================

class BaseWebSocketServer:
    def __init__(self, host="0.0.0.0", port=8765):
        self.host = host
        self.port = port
        self.active = {}

    async def start(self):
        logger.info(f"WebSocket server listening on {self.host}:{self.port}")
        async with websockets.serve(self.handle_client, self.host, self.port):
            await asyncio.Future()

    async def handle_client(self, ws):
        cid = id(ws)
        logger.info(f"New client: {cid}")
        await ws.send(json.dumps({"type": "ready"}))
        try:
            await self.process_audio(ws, cid)
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"Client {cid} disconnected")
        except Exception as e:
            logger.error(f"Error client {cid}: {e}")
            logger.error(traceback.format_exc())
        finally:
            self.active.pop(cid, None)

    async def process_audio(self, ws, cid):
        raise NotImplementedError

class MultimodalADKServer(BaseWebSocketServer):
    def __init__(self, host="0.0.0.0", port=8765):
        super().__init__(host, port)
        # --- MODIFICATION: Added new tools to the agent's tool list ---
        self.agent = Agent(
            name="svenska_agent",
            model=MODEL_NAME,
            instruction=SYSTEM_INSTRUCTION,
            tools=[
                google_search_tool, 
                get_customer_order_details, 
                lookup_faq
            ],
        )
        self.session_service = InMemorySessionService()

    async def process_audio(self, ws, cid):
        self.active[cid] = ws
        user_id, session_id = f"user_{cid}", f"session_{cid}"
        await self.session_service.create_session(
            app_name="svenska_app", user_id=user_id, session_id=session_id
        )

        runner = Runner(
            app_name="svenska_app",
            agent=self.agent,
            session_service=self.session_service
        )
        lrq = LiveRequestQueue()

        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
                ),
            ),
            response_modalities=["AUDIO"],
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    start_of_speech_sensitivity=StartSensitivity.START_SENSITIVITY_HIGH,
                    prefix_padding_ms=100,
                    end_of_speech_sensitivity=EndSensitivity.END_SENSITIVITY_HIGH,
                ),
                activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
                turn_coverage=types.TurnCoverage.TURN_INCLUDES_ALL_INPUT,
            ),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            input_audio_transcription=types.AudioTranscriptionConfig(),
        )

        audio_q = asyncio.Queue()
        last_activity_time = asyncio.Event()

        async with asyncio.TaskGroup() as tg:
            async def recv_audio():
                async for msg in ws:
                    d = json.loads(msg)
                    if d.get("type") == "audio":
                        audio_chunk = base64.b64decode(d["data"])
                        rms = calculate_rms(audio_chunk)
                        print(rms)
                        if rms > SILENCE_THRESHOLD:
                            logger.info("Voice detected, resetting silence timer.")
                            last_activity_time.set()

                        audio_q.put_nowait(audio_chunk)

            async def send_audio():
                while True:
                    chunk = await audio_q.get()
                    mime = f"audio/l16;rate={SEND_SAMPLE_RATE}"
                    lrq.send_realtime(types.Blob(data=chunk, mime_type=mime))
                    audio_q.task_done()

            async def silence_detector():
                while True:
                    try:
                        await asyncio.wait_for(last_activity_time.wait(), timeout=SILENCE_DURATION_SECONDS)
                        last_activity_time.clear()
                    except asyncio.TimeoutError:
                        logger.info(f"User has been silent for over {SILENCE_DURATION_SECONDS} seconds. Ending session.")
                        try:
                            await ws.send(json.dumps({
                                "type": "session_end_due_to_silence",
                                "message": f"No activity detected for {SILENCE_DURATION_SECONDS} seconds. Session ended."
                            }))
                            await asyncio.sleep(0.5)
                        except Exception as e:
                            logger.warning(f"Failed to notify frontend before closing: {e}")
                        try:
                            await self.session_service.delete_session("svenska_app", user_id, session_id)
                        except Exception as e:
                            logger.warning(f"Session cleanup failed: {e}")
                        await ws.close()
                        self.active.pop(cid, None)
                        break

            async def pump_responses():
                async for ev in runner.run_live(
                    user_id=user_id,
                    session_id=session_id,
                    live_request_queue=lrq,
                    run_config=run_config
                ):
                    if ev.error_code:
                        logger.error(f"ADK Error for client {cid}: {ev.error_message} (Code: {ev.error_code})")
                    if ev.content and ev.content.parts:
                        for part in ev.content.parts:
                            if getattr(part, "text", None):
                                await ws.send(json.dumps({"type": "text", "data": part.text}))
                            if getattr(part, "inline_data", None):
                                await ws.send(json.dumps({
                                    "type": "audio",
                                    "data": base64.b64encode(part.inline_data.data).decode("utf-8")
                                }))
                    if ev.turn_complete:
                        await ws.send(json.dumps({"type": "turn_complete"}))
                    if ev.interrupted:
                        logger.warning(f"Agent speech was interrupted by client {cid}.")

            tg.create_task(recv_audio())
            tg.create_task(send_audio())
            tg.create_task(pump_responses())
            tg.create_task(silence_detector())

async def main():
    server = MultimodalADKServer()
    await server.start()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Shutting down")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        traceback.print_exc()

# Add this for gunicorn
from starlette.applications import Starlette
from starlette.websockets import WebSocket

app = Starlette()

@app.websocket_route("/")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    # Note: A new server instance is created for each connection.
    # For shared state, consider a different pattern.
    server = MultimodalADKServer()
    # The original code's handle_client expects a websockets.WebSocketServerProtocol
    # but Starlette provides its own WebSocket object. We need to adapt.
    # A simple approach for this structure is to call the processing logic directly.
    # This assumes `handle_client` can be adapted or the core logic refactored.
    # Let's call process_audio directly, as it contains the main loop.
    await server.process_audio(websocket, id(websocket))
    # `handle_client` in the original code would normally handle closing.
    # Since we are not using the websockets.serve loop, we ensure it's closed.
    if not websocket.client_state.name == 'DISCONNECTED':
        await websocket.close()