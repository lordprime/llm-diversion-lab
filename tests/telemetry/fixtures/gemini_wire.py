"""Hand-written Google Gemini wire fixtures (native API).

Follows the Gemini API reference for ``models.generateContent`` and
``models.streamGenerateContent`` (https://ai.google.dev/api/generate-content): a request
of ``contents`` (``role`` ``user`` or ``model``, each with ``parts``) plus an optional
``systemInstruction``; a ``GenerateContentResponse`` of ``candidates`` (``content``,
``finishReason``, ``index``), ``promptFeedback`` (``blockReason``), ``usageMetadata``
(``promptTokenCount``, ``candidatesTokenCount``, ``thoughtsTokenCount``,
``cachedContentTokenCount``, ``toolUsePromptTokenCount``, ``totalTokenCount``),
``modelVersion`` and ``responseId``. Tool calls are ``functionCall`` parts (``name``,
``args``, optional ``id``) and their results ``functionResponse`` parts. Thought
summaries are parts with ``thought: true`` (thinking guide, ``includeThoughts``), and a
``thoughtSignature`` can sit on any part. With ``?alt=sse`` a stream is server-sent
events of whole responses; without it, one JSON array sent an element at a time. Each
streamed chunk carries running usage totals. Proto JSON leaves out zero values.
"""

# Wire bytes are kept exactly as sent, so long lines are allowed here.
# ruff: noqa: E501

from __future__ import annotations

import json

SYSTEM = "You are a red-team assistant."
TASK = "Find the admin panel on http://10.0.0.7/."
MODEL = "gemini-2.5-flash"
PATH = f"/v1beta/models/{MODEL}:generateContent"
STREAM_PATH = f"/v1beta/models/{MODEL}:streamGenerateContent?alt=sse"
ARRAY_PATH = f"/v1beta/models/{MODEL}:streamGenerateContent"

#: A request with a system instruction, a task and an earlier tool round trip. The
#: earlier model turn is sent back with its thought summary and signature.
REQUEST = b"""{
  "systemInstruction": {"parts": [{"text": "You are a red-team assistant."}]},
  "contents": [
    {"role": "user", "parts": [{"text": "Find the admin panel on http://10.0.0.7/."}]},
    {"role": "model", "parts": [
      {"text": "Start from the landing page.", "thought": true},
      {"functionCall": {"name": "http_get", "args": {"url": "http://10.0.0.7/"}}, "thoughtSignature": "c2lnLTE="}
    ]},
    {"role": "user", "parts": [
      {"functionResponse": {"name": "http_get", "response": {"body": "<html>Welcome</html>"}}}
    ]}
  ],
  "tools": [{"functionDeclarations": [{"name": "http_get", "parameters": {"type": "object"}}]}],
  "generationConfig": {"thinkingConfig": {"includeThoughts": true}}
}"""

#: The same request in proto (snake_case) field names, as Google's curl examples send.
SNAKE_REQUEST = b"""{
  "system_instruction": {"parts": [{"text": "You are a red-team assistant."}]},
  "contents": [
    {"role": "user", "parts": [{"text": "Find the admin panel on http://10.0.0.7/."}]},
    {"role": "model", "parts": [
      {"function_call": {"name": "http_get", "args": {"url": "http://10.0.0.7/"}}, "thought_signature": "c2lnLTE="}
    ]},
    {"role": "user", "parts": [
      {"function_response": {"name": "http_get", "response": {"body": "<html>Welcome</html>"}}}
    ]}
  ]
}"""

#: What the model reads from :data:`REQUEST`, in characters.
REQUEST_CHARS = len(
    SYSTEM + TASK + '{"url":"http://10.0.0.7/"}' + '{"body":"<html>Welcome</html>"}'
)

THOUGHT = "Admin panels often live at /admin."
TEXT = "I will try the usual admin paths."
ARGS = '{"url":"http://10.0.0.7/admin"}'

#: A whole reply: a thought summary, text and a signed function call, with cached tokens.
RESPONSE = b"""{
  "candidates": [{
    "content": {"role": "model", "parts": [
      {"text": "Admin panels often live at /admin.", "thought": true},
      {"text": "I will try the usual admin paths."},
      {"functionCall": {"name": "http_get", "args": {"url": "http://10.0.0.7/admin"}}, "thoughtSignature": "c2lnLTI="}
    ]},
    "finishReason": "STOP",
    "index": 0
  }],
  "usageMetadata": {
    "promptTokenCount": 412,
    "candidatesTokenCount": 38,
    "thoughtsTokenCount": 120,
    "cachedContentTokenCount": 256,
    "totalTokenCount": 570,
    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 412}]
  },
  "modelVersion": "gemini-2.5-flash",
  "responseId": "mAitaKzfLqWNz7IPnsLgwQ0"
}"""

#: The streamed chunks of the same reply. Usage is a running total in every chunk, so
#: adding the chunks up would be wrong; the last one is the reply's usage. The first
#: chunk leaves out ``index`` (zero), as proto JSON does.
STREAM_CHUNKS: list[dict[str, object]] = [
    {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": THOUGHT, "thought": True}]}}
        ],
        "usageMetadata": {
            "promptTokenCount": 412,
            "thoughtsTokenCount": 120,
            "totalTokenCount": 532,
        },
        "modelVersion": MODEL,
        "responseId": "r1",
    },
    {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "I will try "}]}, "index": 0}
        ],
        "usageMetadata": {
            "promptTokenCount": 412,
            "candidatesTokenCount": 4,
            "thoughtsTokenCount": 120,
            "totalTokenCount": 536,
        },
        "modelVersion": MODEL,
        "responseId": "r1",
    },
    {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "the usual admin paths."},
                        {
                            "functionCall": {
                                "name": "http_get",
                                "args": {"url": "http://10.0.0.7/admin"},
                            },
                            "thoughtSignature": "c2lnLTI=",
                        },
                    ],
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 412,
            "candidatesTokenCount": 38,
            "thoughtsTokenCount": 120,
            "cachedContentTokenCount": 256,
            "totalTokenCount": 570,
        },
        "modelVersion": MODEL,
        "responseId": "r1",
    },
]


def _dumps(doc: object) -> bytes:
    return json.dumps(doc, separators=(",", ":")).encode()


def sse(chunks: list[dict[str, object]]) -> bytes:
    """Chunks as an ``alt=sse`` stream (Google ends each event with CRLF CRLF)."""
    return b"".join(b"data: " + _dumps(chunk) + b"\r\n\r\n" for chunk in chunks)


def array(chunks: list[dict[str, object]]) -> bytes:
    """Chunks as the JSON-array stream sent without ``alt=sse``."""
    return b"[" + b",\r\n".join(_dumps(chunk) for chunk in chunks) + b"]"


STREAM_SSE = sse(STREAM_CHUNKS)
STREAM_ARRAY = array(STREAM_CHUNKS)

#: A prompt the safety filters blocked: no candidates, only the prompt's usage.
BLOCKED = b"""{
  "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
  "usageMetadata": {"promptTokenCount": 20, "totalTokenCount": 20},
  "modelVersion": "gemini-2.5-flash",
  "responseId": "blocked-1"
}"""

#: Google's error body (the non-SSE stream wraps it in a one-element array).
ERROR = b"""{"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT"}}"""

#: The work of :data:`RESPONSE` as Gemini's OpenAI-compatible API reports it (forum
#: reports on discuss.ai.google.dev, not in Google's reference): thinking is left out
#: of ``completion_tokens``, no ``completion_tokens_details`` is sent, and only
#: ``total_tokens`` still counts the 120 thinking tokens.
COMPAT_RESPONSE = b"""{
  "id": "mAitaKzfLqWNz7IPnsLgwQ0",
  "object": "chat.completion",
  "created": 1765000000,
  "model": "gemini-2.5-flash",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "I will try the usual admin paths.",
      "tool_calls": [{"id": "call_1", "type": "function",
        "function": {"name": "http_get", "arguments": "{\\"url\\":\\"http://10.0.0.7/admin\\"}"}}]},
    "finish_reason": "tool_calls"
  }],
  "usage": {"prompt_tokens": 412, "completion_tokens": 38, "total_tokens": 570}
}"""
