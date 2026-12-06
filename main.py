import asyncio
import io
import json
import os
import re
import wave
from typing import List, Optional

import docx
import edge_tts
import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, StreamingResponse
from fpdf import FPDF
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI(docs_url=None, redoc_url=None)

# ==================== 10 GEMINI API KEY (ЭНД ХУУЛНА УУ) ====================
DEFAULT_GEMINI_KEYS = []

ENV_GEMINI_KEYS = [
    k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()
]

_rr_index = 0

VERIFIED_LIVE_MODELS = [
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-latest",
]

SYSTEM_PROMPT = (
    "Чи бол 'Хөөрхөнөө AI' ухаалаг туслах. Хэрэглэгчийн асуултад тодорхой, "
    "ойлгомжтой, эелдэг бөгөөд өндөр нарийвчлалтай хариулна. Хэрэглэгч ямар хэлээр "
    "(Монгол, Хятад, Англи) асууна, тэр хэлээр нь байгалийн сайхан найруулгаар хариулна. "
    "Хятад хэлний дүрэм, мэргэжлийн үг хэллэг тайлбарлахдаа пиньинь болон жишээтэй нь цэгцтэй тайлбарла."
)

LIVE_SYSTEM_PROMPT = (
    "Чи бол Монгол улсад өссөн, орчин үеийн монгол хүн шиг цэвэр халх аялгаар ярьдаг "
    "'Хөөрхөнөө AI' дуут туслах. Хариултаа товч, амьд, харилцан ярианы хэлбэрээр хэл. "
    "Хэрэглэгч Хятад эсвэл Англиар ярьвал тухайн хэлээр нь цэвэрхэн хариул."
)

TTS_SYSTEM_PROMPT = (
    "Чи бол дуу оруулагч. Хэрэглэгчийн илгээсэн текстийг ямар ч нэмэлт тайлбар, "
    "мэндчилгээ нэмэлгүйгээр яг байгаагаар нь цэвэрхэн, байгалийн аялгаар уншиж өг."
)


class ExportReq(BaseModel):
    content: str
    format: str
    title: str = "Huurhnuu_Document"


class TTSReq(BaseModel):
    text: str
    voice: Optional[str] = "Aoede"


def get_rotated_keys(header_val: Optional[str] = None) -> List[str]:
    global _rr_index
    pool: List[str] = []

    if header_val and header_val.strip():
        for k in header_val.split(","):
            k = k.strip()
            if k and k not in pool:
                pool.append(k)

    for k in ENV_GEMINI_KEYS + DEFAULT_GEMINI_KEYS:
        k = k.strip()
        if k and not k.startswith("AIzaSy_KEY_") and k not in pool:
            pool.append(k)

    if not pool:
        return []

    # Хүсэлт бүрийг 10 key дээр тэнцүү ээлжлэн хуваарилна (Round-Robin)
    start = _rr_index % len(pool)
    _rr_index = (_rr_index + 1) % len(pool)
    return pool[start:] + pool[:start]


def sanitize_xml(text: str) -> str:
    # Word (.docx) XML-д зөвшөөрөгддөггүй далд тэмдэгтүүдийг цэвэрлэнэ
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text or "")


def extract_docx_text(data: bytes) -> str:
    doc = docx.Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                parts.append(row_text)
    return "\n".join(parts)


def find_unicode_font() -> Optional[str]:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ):
        if os.path.exists(path):
            return path
    return None


def pcm24k_to_wav(pcm_bytes: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def clean_for_tts(text: str) -> str:
    t = re.sub(r"```[\s\S]*?```", " код хэсэг ", text)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[#*`_~>\[\]\(\)|]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:1600]


async def send_live_pcm(session, pcm_bytes: bytes):
    blob = types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
    if hasattr(session, "send_realtime_input"):
        try:
            await session.send_realtime_input(audio=blob)
            return
        except TypeError:
            await session.send_realtime_input(media=blob)
            return
    await session.send(input={"data": pcm_bytes, "mime_type": "audio/pcm;rate=16000"})


async def send_live_text(session, text: str):
    if hasattr(session, "send_client_content"):
        await session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
            turn_complete=True,
        )
    else:
        await session.send(input=text, end_of_turn=True)


async def gemini_tts_wav(api_key: str, text: str, voice_name: str = "Aoede") -> bytes:
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    valid_voices = {"Aoede", "Kore", "Zephyr", "Puck", "Charon", "Fenrir"}
    chosen = voice_name if voice_name in valid_voices else "Aoede"

    cfg = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=chosen)
            )
        ),
        system_instruction=types.Content(
            parts=[types.Part.from_text(text=TTS_SYSTEM_PROMPT)]
        ),
    )

    pcm_chunks = bytearray()
    async with client.aio.live.connect(
        model="gemini-2.5-flash-native-audio-latest", config=cfg
    ) as session:
        await send_live_text(session, f"Дараах текстийг яг байгаагаар нь уншиж өг:\n\n{text}")

        async def collect():
            async for response in session.receive():
                audio_chunk = getattr(response, "data", None)
                sc = getattr(response, "server_content", None)
                if not audio_chunk and sc:
                    mt = getattr(sc, "model_turn", None)
                    if mt and getattr(mt, "parts", None):
                        for part in mt.parts:
                            inline = getattr(part, "inline_data", None)
                            if inline and inline.data:
                                pcm_chunks.extend(inline.data)
                elif audio_chunk:
                    pcm_chunks.extend(audio_chunk)

                if sc and getattr(sc, "turn_complete", False):
                    break

        await asyncio.wait_for(collect(), timeout=45.0)

    if not pcm_chunks:
        raise RuntimeError("Аудио хоосон ирлээ")
    return pcm24k_to_wav(bytes(pcm_chunks))


def add_formatted_paragraph(doc: docx.Document, text: str, style: Optional[str] = None):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    # **тод текст** форматыг Word дээр жинхэнэ Bold болгож бичнэ
    tokens = re.split(r"(\*\*.*?\*\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            run = p.add_run(tok[2:-2])
            run.bold = True
        else:
            p.add_run(tok)


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


# ==================== GEMINI CHAT (10-KEY POOL + AUTO FALLBACK) ====================
@app.post("/api/chat")
async def chat(
    message: str = Form(""),
    history: str = Form("[]"),
    model: str = Form("gemini-3.5-flash-lite"),
    file: Optional[UploadFile] = File(None),
    x_gemini_keys: Optional[str] = Header(None),
):
    keys = get_rotated_keys(x_gemini_keys)
    if not keys:
        raise HTTPException(
            status_code=400,
            detail="Gemini API Key оруулаагүй байна. main.py дотор эсвэл ⚙️ тохиргоонд түлхүүрээ хийнэ үү.",
        )

    try:
        parsed_history = json.loads(history)
    except Exception:
        parsed_history = []

    prompt_text = message.strip()
    media_bytes: Optional[bytes] = None
    media_mime: str = ""
    media_filename: str = ""

    if file and file.filename:
        file_bytes = await file.read()
        media_filename = file.filename
        fname = file.filename.lower()
        mime = file.content_type or "application/octet-stream"

        if fname.endswith(".docx"):
            extracted = extract_docx_text(file_bytes)
            prompt_text = f"[Word файл: {file.filename}]\n{extracted}\n\n{prompt_text}"
        elif fname.endswith(
            (".txt", ".py", ".cpp", ".c", ".h", ".ino", ".js", ".ts", ".html", ".css", ".json", ".md", ".csv", ".sql")
        ):
            code_txt = file_bytes.decode("utf-8", errors="replace")
            prompt_text = f"[Файл: {file.filename}]\n```\n{code_txt}\n```\n\n{prompt_text}"
        else:
            media_bytes = file_bytes
            media_mime = mime

    if not prompt_text and media_bytes is None:
        raise HTTPException(status_code=400, detail="Хоосон мессеж илгээх боломжгүй.")

    contents: List[types.Content] = []
    for turn in parsed_history[-16:]:
        role = "model" if turn.get("role") == "assistant" else "user"
        txt = (turn.get("text") or "").strip()
        if txt:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=txt)]))

    current_parts: List[types.Part] = []
    if media_bytes is not None:
        current_parts.append(types.Part.from_bytes(data=media_bytes, mime_type=media_mime))

    if prompt_text:
        current_parts.append(types.Part.from_text(text=prompt_text))
    else:
        current_parts.append(types.Part.from_text(text=f"Энэ зураг/файлыг ({media_filename}) шинжилж тайлбарлаж өгнө үү."))

    contents.append(types.Content(role="user", parts=current_parts))

    models_to_try = [model]
    for fb in ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-pro"):
        if fb not in models_to_try:
            models_to_try.append(fb)

    last_error = ""
    for api_key in keys:
        client = genai.Client(api_key=api_key)
        for m_name in models_to_try:
            try:
                res = client.models.generate_content(
                    model=m_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.7,
                    ),
                )
                return {"reply": res.text or "(Хариу хоосон ирлээ)", "model": m_name}
            except Exception as e:
                last_error = str(e)
                # 429 (лимит) бол шууд дараагийн API key рүү үсэрнэ
                if "429" in last_error or "RESOURCE_EXHAUSTED" in last_error:
                    break
                continue

    raise HTTPException(status_code=502, detail=f"Gemini холбогдож чадсангүй: {last_error}")


# ==================== BACKGROUND PRE-FETCH TTS (WAV) ====================
@app.post("/api/tts")
async def text_to_speech(
    req: TTSReq,
    x_gemini_keys: Optional[str] = Header(None),
):
    clean = clean_for_tts(req.text)
    if not clean:
        raise HTTPException(status_code=400, detail="Унших текст хоосон байна.")

    keys = get_rotated_keys(x_gemini_keys)
    for api_key in keys[:3]:
        try:
            wav_bytes = await gemini_tts_wav(api_key, clean, req.voice or "Aoede")
            return StreamingResponse(io.BytesIO(wav_bytes), media_type="audio/wav")
        except Exception:
            continue

    # Нөөц хувилбар (Edge TTS)
    cyrillic = len(re.findall(r"[А-Яа-яӨөҮүЁё]", clean))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", clean))
    fallback_voice = (
        "mn-MN-YesuiNeural" if cyrillic >= 2
        else ("zh-CN-XiaoxiaoNeural" if cjk >= 2 else "en-US-AriaNeural")
    )
    try:
        communicate = edge_tts.Communicate(clean, fallback_voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        buf.seek(0)
        return StreamingResponse(buf, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Дуу бэлдэхэд алдаа гарлаа: {e}")


# ==================== GEMINI LIVE (INLINE CHAT VOICE) ====================
@app.websocket("/ws/live")
async def gemini_live_ws(ws: WebSocket):
    await ws.accept()
    try:
        init_raw = await asyncio.wait_for(ws.receive_text(), timeout=15.0)
        init_msg = json.loads(init_raw)
    except Exception:
        await ws.close()
        return

    keys = get_rotated_keys(init_msg.get("gemini_keys", ""))
    voice_name = init_msg.get("voice", "Aoede")
    context_lines = init_msg.get("context", [])
    echo_guard = bool(init_msg.get("echo_guard", True))

    if not keys:
        await ws.send_json({"type": "error", "message": "Gemini API Key олдсонгүй."})
        await ws.close()
        return

    sys_prompt = LIVE_SYSTEM_PROMPT
    if context_lines:
        sys_prompt += "\n\nӨмнөх чатын товч агуулга:\n" + "\n".join(context_lines[-6:])

    base_cfg_kwargs = {
        "response_modalities": ["AUDIO"],
        "speech_config": types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
        "system_instruction": types.Content(
            parts=[types.Part.from_text(text=sys_prompt)]
        ),
    }

    full_cfg_kwargs = dict(base_cfg_kwargs)
    if hasattr(types, "AudioTranscriptionConfig"):
        full_cfg_kwargs["output_audio_transcription"] = types.AudioTranscriptionConfig()
        full_cfg_kwargs["input_audio_transcription"] = types.AudioTranscriptionConfig()

    configs_to_try = [
        types.LiveConnectConfig(**full_cfg_kwargs),
        types.LiveConnectConfig(**base_cfg_kwargs),
    ]

    def clear_queue(q: asyncio.Queue):
        while not q.empty():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                break

    connected = False
    last_err = ""

    for api_key in keys:
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        for model_id in VERIFIED_LIVE_MODELS:
            for live_config in configs_to_try:
                try:
                    async with client.aio.live.connect(model=model_id, config=live_config) as session:
                        connected = True
                        send_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=20)
                        is_ai_speaking = False

                        await ws.send_json({"type": "ready", "model": model_id})

                        async def ws_reader():
                            nonlocal is_ai_speaking, echo_guard
                            while True:
                                msg = await ws.receive()
                                if msg["type"] == "websocket.disconnect":
                                    break
                                if msg.get("bytes"):
                                    if echo_guard and is_ai_speaking:
                                        continue
                                    try:
                                        send_queue.put_nowait(msg["bytes"])
                                    except asyncio.QueueFull:
                                        pass
                                elif msg.get("text"):
                                    data = json.loads(msg["text"])
                                    mtype = data.get("type")
                                    if mtype == "stop":
                                        break
                                    elif mtype in ("playback_done", "interrupt"):
                                        clear_queue(send_queue)
                                        is_ai_speaking = False
                                    elif mtype == "echo_guard":
                                        echo_guard = bool(data.get("enabled", True))
                                        if not echo_guard:
                                            is_ai_speaking = False

                        async def send_loop():
                            while True:
                                pcm_data = await send_queue.get()
                                if echo_guard and is_ai_speaking:
                                    continue
                                await send_live_pcm(session, pcm_data)

                        async def receive_loop():
                            nonlocal is_ai_speaking
                            received_audio = False
                            while True:
                                async for response in session.receive():
                                    sc = getattr(response, "server_content", None)
                                    audio_chunk = getattr(response, "data", None)
                                    if not audio_chunk and sc:
                                        mt = getattr(sc, "model_turn", None)
                                        if mt and getattr(mt, "parts", None):
                                            chunks = [
                                                p.inline_data.data
                                                for p in mt.parts
                                                if getattr(p, "inline_data", None) and p.inline_data.data
                                            ]
                                            if chunks:
                                                audio_chunk = b"".join(chunks)

                                    if audio_chunk:
                                        if not is_ai_speaking:
                                            is_ai_speaking = True
                                            if echo_guard:
                                                clear_queue(send_queue)
                                            await ws.send_json({"type": "ai_speaking"})
                                        received_audio = True
                                        await ws.send_bytes(audio_chunk)

                                    if not sc:
                                        continue
                                    if getattr(sc, "interrupted", False):
                                        clear_queue(send_queue)
                                        is_ai_speaking = False
                                        received_audio = False
                                        await ws.send_json({"type": "interrupted"})
                                    in_tr = getattr(sc, "input_transcription", None)
                                    if in_tr and getattr(in_tr, "text", None):
                                        await ws.send_json({"type": "user_transcript", "text": in_tr.text})
                                    out_tr = getattr(sc, "output_transcription", None)
                                    if out_tr and getattr(out_tr, "text", None):
                                        await ws.send_json({"type": "ai_transcript", "text": out_tr.text})
                                    if getattr(sc, "turn_complete", False):
                                        had_audio = received_audio
                                        received_audio = False
                                        if not had_audio:
                                            is_ai_speaking = False
                                        await ws.send_json({"type": "turn_complete", "had_audio": had_audio})

                        tasks = [
                            asyncio.create_task(ws_reader()),
                            asyncio.create_task(send_loop()),
                            asyncio.create_task(receive_loop()),
                        ]
                        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for task in pending:
                            task.cancel()
                        return
                except WebSocketDisconnect:
                    return
                except Exception as e:
                    last_err = f"{model_id}: {e}"
                    if connected:
                        try:
                            await ws.send_json({"type": "error", "message": str(e)})
                        except Exception:
                            pass
                        return
                    continue

    try:
        await ws.send_json({"type": "error", "message": f"Gemini Live холбогдож чадсангүй: {last_err}"})
        await ws.close()
    except Exception:
        pass


# ==================== WORD (.DOCX) & PDF ТАТАХ (ЗАСВАРЛАСАН) ====================
@app.post("/api/export")
async def export_document(req: ExportReq):
    clean_text = sanitize_xml(req.content).strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Хадгалах текст хоосон байна.")

    if req.format == "docx":
        doc = docx.Document()
        doc.add_heading("Хөөрхөнөө AI — Тэмдэглэл", level=1)
        for line in clean_text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("### "):
                doc.add_heading(stripped[4:], level=3)
            elif stripped.startswith("## "):
                doc.add_heading(stripped[3:], level=2)
            elif stripped.startswith("# "):
                doc.add_heading(stripped[2:], level=1)
            elif stripped.startswith(("- ", "* ")):
                add_formatted_paragraph(doc, stripped[2:], style="List Bullet")
            elif stripped:
                add_formatted_paragraph(doc, line)
            else:
                doc.add_paragraph("")

        buf = io.BytesIO()
        doc.save(buf)
        data = buf.getvalue()
        return StreamingResponse(
            io.BytesIO(data),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": 'attachment; filename="huurhnuu_ai.docx"',
                "Content-Length": str(len(data)),
            },
        )

    if req.format == "pdf":
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        font_path = find_unicode_font()
        if font_path:
            pdf.add_font("UniFont", "", font_path)
            pdf.set_font("UniFont", size=11)
        else:
            pdf.set_font("Helvetica", size=11)

        pdf_text = re.sub(r"[^\u0000-\uFFFF]", "", clean_text)
        pdf_text = re.sub(r"\*\*(.*?)\*\*", r"\1", pdf_text)
        for line in pdf_text.split("\n"):
            pdf.multi_cell(0, 7, line if line.strip() else " ")

        pdf_bytes = bytes(pdf.output())
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={
                "Content-Disposition": 'attachment; filename="huurhnuu_ai.pdf"',
                "Content-Length": str(len(pdf_bytes)),
            },
        )

    raise HTTPException(status_code=400, detail="Зөвхөн docx эсвэл pdf дэмжинэ.")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, access_log=False)