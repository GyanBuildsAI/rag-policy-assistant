"""Chat with the Policy Assistant in the terminal (streaming, remembers the conversation).
Run:  python cli.py          type 'exit' to quit
"""
from app.assistant import PolicyAssistant

bot = PolicyAssistant()
history: list[dict] = []
print("Policy Assistant. Ask about leave, travel, IT security, remote work, conduct. ('exit' to quit)\n")
while True:
    q = input("You: ").strip()
    if q.lower() in ("exit", "quit", ""):
        break
    reply, sources = "", []
    print("Bot: ", end="", flush=True)
    for ev in bot.stream(q, history):
        if ev["type"] == "sources":
            sources = ev["sources"]
            if ev["standalone_question"] != q:
                print(f"(understood as: {ev['standalone_question']})\n     ", end="")
        elif ev["type"] == "token":
            reply += ev["content"]
            print(ev["content"], end="", flush=True)
    print("\n     sources: " + "; ".join(f"[{s['n']}] {s['source']} {s['section']}" for s in sources) + "\n")
    history += [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]
