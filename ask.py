import json
import requests

transcript = """
Me: We moved about sixty percent of traffic last week, and error rates stayed flat.
Them: Can you walk us through the rollback plan?
"""

instruction = """
You are helping me in a work meeting.
Write only the words I should say out loud.
Keep it to 2 short sentences.
If you don't know the facts, say I will check and get back to them.
"""

reply = requests.post(
    "http://127.0.0.1:11434/api/generate",
    json={"model": "llama3.2:3b", "prompt": instruction + transcript},
    stream=True,
)

for line in reply.iter_lines():
    chunk = json.loads(line)
    print(chunk["response"], end="", flush=True)