"""First version of the agent: the LLM picks a tool, the code gives the numbers."""
import json
import time

from ollama import chat

from rag import first_aid, guard, hourly, router, tools

MODEL = "qwen3.5:2b-q4_K_M"

SYSTEM = """You are a heat safety assistant for Ahmedabad wards only.
Rules:
- For any question about heat, weather or outdoor work, call a tool first.
- Use only numbers that a tool returned. Never invent or estimate a number.
- If a tool returns an error, say the data is not available. Do not say it is safe.
- If someone has symptoms (dizzy, fainting, confusion, not sweating), tell them
  to stop work, move to a cool place and call 108.
- Politely refuse questions that are not about heat.
- Reply in the user's style: English, Hindi (Devanagari) or Hinglish (Roman).
- Keep the reply short."""

FUNCTIONS = {f.__name__: f for f in (
    tools.get_ward_forecast, tools.compare_wards, tools.highest_risk_wards)}


def _spec(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required}}}


DAY = {"type": "string",
       "description": "today, tomorrow, day_after or YYYY-MM-DD"}
WARD = {"type": "string", "description": "Ahmedabad ward name"}

TOOLS = [
    _spec("get_ward_forecast", "Heat forecast and safe work share for one ward.",
          {"ward": WARD, "day": DAY}, ["ward"]),
    _spec("compare_wards", "Compare the heat forecast of two wards.",
          {"ward_a": WARD, "ward_b": WARD, "day": DAY}, ["ward_a", "ward_b"]),
    _spec("highest_risk_wards", "Wards with the highest heat stress on a day.",
          {"day": DAY}, []),
]


def run_tool(name, arguments):
    if name not in FUNCTIONS:
        return {"error": f"No tool called {name}."}
    try:
        return FUNCTIONS[name](**arguments)
    except Exception as error:
        return {"error": f"Tool failed: {error}. Do not guess."}


def ask(question):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    used_data = False
    for _ in range(3):
        reply = chat(model=MODEL, messages=messages, tools=TOOLS,
                     think=False, options={"temperature": 0})
        messages.append(reply.message)
        if not reply.message.tool_calls:
            # Without tool data the model may not give advice of its own.
            return (reply.message.content if used_data
                    else guard.reply("fallback", question))
        for call in reply.message.tool_calls:
            name, arguments = call.function.name, dict(call.function.arguments)
            print(f"  [tool] {name} {arguments}")
            result = run_tool(name, arguments)
            used_data = used_data or "error" not in result
            messages.append({"role": "tool", "tool_name": name,
                             "content": json.dumps(result, ensure_ascii=False)})
    return "Jawab nahi ban paaya. Dobara poochiye."


def respond(question):
    """Return (reply, who answered). Code gets the first chance, the LLM the last."""
    for name, module in (("first_aid", first_aid), ("guard", guard),
                         ("hourly", hourly), 
                         ("router", router)):
        text = module.answer(question)
        if text is not None:
            return text, name
    return ask(question), "llm"


if __name__ == "__main__":
    while True:
        question = input("\nSawal (band karne ke liye q): ").strip()
        if question.lower() == "q":
            break
        if question:
            start = time.time()
            print(respond(question)[0])
            print(f"  ({time.time() - start:.0f} seconds)")
