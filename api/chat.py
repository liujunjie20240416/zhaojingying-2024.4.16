import asyncio
import base64
import json
import os
import re
import threading
import uuid
from queue import Queue

import lancedb
import websockets
from django.db import connection
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_community.vectorstores import LanceDB
from langchain_core.messages import HumanMessage, BaseMessageChunk, SystemMessage, AIMessage

from ai.custom_embeddings import CustomEmbeddings
from api.deps import get_current_user
from api.schemas import ChatRequest
from web.models.character import Character
from web.models.friend import Friend, Message, SystemPrompt
from ai.chat_graph import ChatGraph
from ai.memory_update import update_memory

router = APIRouter()

# LanceDB 存储目录
import pathlib
_STORAGE_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "ai" / "documents" / "lancedb_storage")


def _pre_search_memory(user_message: str, friend) -> str:
    """
    静默检索相关聊天记忆，不依赖 LLM 工具调用。
    判断用户是否在问过去的事，如果是则自动检索并返回上下文。
    """
    # 检查是否有聊天记录数据
    character = friend.character
    if not character.chat_sender_name:
        return ""

    lance_table = f"wechat_{character.id}"
    fts_table = f"chat_fts_{character.id}"

    # 检查数据
    try:
        db = lancedb.connect(_STORAGE_DIR)
        if lance_table not in db.table_names():
            return ""
    except Exception:
        return ""

    # ── FTS5 关键词搜索 ──
    fts_results: list[str] = []
    keywords = re.findall(r"[\u4e00-\u9fff]{2,4}|[a-zA-Z]{3,}", user_message)
    with connection.cursor() as c:
        # MATCH
        if keywords:
            safe_query = " OR ".join(f'"{kw}"' for kw in keywords)
            try:
                c.execute(
                    f'SELECT sender, timestamp, content FROM "{fts_table}" '
                    f'WHERE "{fts_table}" MATCH %s ORDER BY rank LIMIT 5',
                    [safe_query],
                )
                for row in c.fetchall():
                    char_name = character.name  # "赵晶莹"
                    if row[0] == character.chat_sender_name:
                        line = f"[{row[1]}] {char_name}：{row[2]}"
                    else:
                        line = f"[{row[1]}] 对方：{row[2]}"
                    fts_results.append(line)
            except Exception:
                pass
        # LIKE 兜底
        for kw in keywords[:3]:
            try:
                c.execute(
                    f'SELECT sender, timestamp, content FROM "{fts_table}" '
                    f'WHERE content LIKE %s LIMIT 2',
                    [f"%{kw}%"],
                )
                for row in c.fetchall():
                    char_name = character.name
                    if row[0] == character.chat_sender_name:
                        line = f"[{row[1]}] {char_name}：{row[2]}"
                    else:
                        line = f"[{row[1]}] 对方：{row[2]}"
                    if line not in fts_results:
                        fts_results.append(line)
            except Exception:
                pass

    # ── LanceDB 语义搜索 ──
    try:
        embeddings = CustomEmbeddings()
        vdb = LanceDB(connection=db, embedding=embeddings, table_name=lance_table)
        docs = vdb.similarity_search(user_message, k=3)
        semantic_parts = []
        for doc in docs:
            text = doc.page_content[:500]
            # 去掉片段编号头
            text = re.sub(r"^# .+?\n", "", text)
            # 改写发送人为 角色名 / 对方
            cname = character.name
            sender_name = character.chat_sender_name
            text = re.sub(
                rf"\] {re.escape(sender_name)}:",
                f"] {cname}：",
                text
            )
            text = re.sub(
                rf"\] (?!{re.escape(cname)}：)(\S+?):",
                r"] 对方：",
                text
            )
            semantic_parts.append(text)
        semantic = "\n---\n".join(semantic_parts)
    except Exception:
        semantic = ""

    if not fts_results and not semantic:
        return ""

    parts = []
    if fts_results:
        parts.append("\n".join(fts_results[:8]))
    if semantic:
        parts.append(semantic)

    return (
        f"【以下是你们的真实聊天记录，必须据此回答，严禁编造。你是{character.name}】\n"
        + "\n---\n".join(parts)
    )


def add_system_prompt(state, friend):
    msgs = state["messages"]
    user_msg = msgs[-1].content if msgs else ""

    # ── 静默检索相关记忆 ──
    memory_context = _pre_search_memory(user_msg, friend)

    # ── 角色设定 ──
    system_prompts = SystemPrompt.objects.filter(title="回复").order_by("order_number")
    prompt = ""
    for sp in system_prompts:
        prompt += sp.prompt

    prompt += f"\n【角色性格】\n{friend.character.profile}\n"
    prompt += f"【长期记忆】\n{friend.memory}\n"

    # 记忆注入 — 放在最后，优先级最高
    if memory_context:
        prompt += f"\n{memory_context}\n"
    return {"messages": [SystemMessage(prompt)] + msgs}


def add_recent_messages(state, friend):
    msgs = state["messages"]
    message_raw = list(Message.objects.filter(friend=friend).order_by("-id")[:10])
    message_raw.reverse()
    messages = []
    for m in message_raw:
        messages.append(HumanMessage(m.user_message))
        messages.append(AIMessage(m.output))
    return {"messages": msgs[:1] + messages + msgs[-1:]}


async def tts_sender(app, inputs, mq, ws, task_id):
    async for msg, metadata in app.astream(
        inputs, stream_mode="messages"
    ):
        if isinstance(msg, BaseMessageChunk):
            if msg.content:
                await ws.send(
                    json.dumps(
                        {
                            "header": {
                                "action": "continue-task",
                                "task_id": task_id,
                                "streaming": "duplex",
                            },
                            "payload": {"input": {"text": msg.content}},
                        }
                    )
                )
                mq.put_nowait({"content": msg.content})
            if hasattr(msg, "usage_metadata") and msg.usage_metadata:
                mq.put_nowait({"usage": msg.usage_metadata})
    await ws.send(
        json.dumps(
            {
                "header": {
                    "action": "finish-task",
                    "task_id": task_id,
                    "streaming": "duplex",
                },
                "payload": {"input": {}},
            }
        )
    )


async def tts_receiver(mq, ws):
    async for msg in ws:
        if isinstance(msg, bytes):
            audio = base64.b64encode(msg).decode("utf-8")
            mq.put_nowait({"audio": audio})
        else:
            data = json.loads(msg)
            event = data["header"]["event"]
            if event in ["task-finished", "task-failed"]:
                break


async def run_tts_tasks(app, inputs, mq, voice_id):
    task_id = uuid.uuid4().hex
    api_key = os.getenv("API_KEY")
    wss_url = os.getenv("WSS_URL")
    headers = {"Authorization": f"Bearer {api_key}"}
    async with websockets.connect(wss_url, additional_headers=headers, proxy=None) as ws:
        await ws.send(
            json.dumps(
                {
                    "header": {
                        "action": "run-task",
                        "task_id": task_id,
                        "streaming": "duplex",
                    },
                    "payload": {
                        "task_group": "audio",
                        "task": "tts",
                        "function": "SpeechSynthesizer",
                        "model": "cosyvoice-v3-flash",
                        "parameters": {
                            "text_type": "PlainText",
                            "voice": voice_id,
                            "format": "mp3",
                            "sample_rate": 22050,
                            "volume": 50,
                            "rate": 1.25,
                            "pitch": 1,
                        },
                        "input": {},
                    },
                }
            )
        )
        async for msg in ws:
            if json.loads(msg)["header"]["event"] == "task-started":
                break
        await asyncio.gather(
            tts_sender(app, inputs, mq, ws, task_id),
            tts_receiver(mq, ws),
        )


def work(app, inputs, mq, voice_id):
    try:
        asyncio.run(run_tts_tasks(app, inputs, mq, voice_id))
    finally:
        mq.put_nowait(None)


def event_stream(app, inputs, friend, message):
    mq = Queue()
    thread = threading.Thread(
        target=work,
        args=(app, inputs, mq, friend.character.voice.voice_id),
    )
    thread.start()

    full_output = ""
    full_usage = {}
    while True:
        msg = mq.get()
        if not msg:
            break
        if msg.get("content", None):
            full_output += msg["content"]
            yield f"data: {json.dumps({'content': msg['content']}, ensure_ascii=False)}\n\n"
        if msg.get("audio", None):
            yield f"data: {json.dumps({'audio': msg['audio']}, ensure_ascii=False)}\n\n"
        if msg.get("usage", None):
            full_usage = msg["usage"]

    yield "data: [DONE]\n\n"
    input_tokens = full_usage.get("input_tokens", 0)
    output_tokens = full_usage.get("output_tokens", 0)
    total_tokens = full_usage.get("total_tokens", 0)
    Message.objects.create(
        friend=friend,
        user_message=message[:500],
        input=json.dumps(
            [m.model_dump() for m in inputs["messages"]],
            ensure_ascii=False,
        )[:10000],
        output=full_output[:500],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )
    if Message.objects.filter(friend=friend).count() % 1 == 0:
        update_memory(friend)


@router.post("/api/friend/message/chat/")
def chat(data: ChatRequest, user=Depends(get_current_user)):
    message = data.message.strip()
    if not message:
        return {"result": "消息不能为空"}

    friends = Friend.objects.filter(pk=data.friend_id, me__user=user)
    if not friends.exists():
        return {"result": "好友不存在"}

    friend = friends.first()
    app = ChatGraph.create_app(
        character_id=friend.character.id,
        character_name=friend.character.name,
        chat_sender_name=friend.character.chat_sender_name or friend.character.name,
    )

    inputs = {"messages": [HumanMessage(message)]}
    inputs = add_system_prompt(inputs, friend)
    inputs = add_recent_messages(inputs, friend)

    return StreamingResponse(
        event_stream(app, inputs, friend, message),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
