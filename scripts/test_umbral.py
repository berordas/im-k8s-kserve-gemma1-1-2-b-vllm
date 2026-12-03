"""Prueba de inferencia del agente Umbral desplegado en KServe (GKE, CPU).

Reproduce el formato del entrenamiento: prompt de sistema del agente + expediente
("CASE FILE") + herramientas en el formato nativo de Qwen3, sin modo thinking.
Se envía ya renderizado a /openai/v1/completions y mide latencia y tokens/s.

Uso (Cloud Shell):
  export INGRESS_HOST=... SERVICE_HOSTNAME=...
  python3 scripts/test_umbral.py
"""
import json, os, time, urllib.request
from pathlib import Path

HOST = os.environ["INGRESS_HOST"]
SERVICE = os.environ["SERVICE_HOSTNAME"]
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "150"))
# Herramientas incluidas en el prompt. Con las 15 el prompt pasa de 5.000 tokens y en CPU
# supera los 10 minutos; por defecto se usan las 6 del flujo de "rentabilidad neta".
# TOOLS=all usa las 15, como en el entrenamiento.
TOOLS = os.environ.get("TOOLS", "record_property,record_investor,analyze_property,find_levers,what_if,final_answer")

SYSTEM = """You are Umbral, a sharp analyst of buy-to-let housing investment in Spain.
You know the legal tricks ("palancas") that change what an investment returns, and you prove
each one with numbers from the rule engine and with the text of the law.

Work in a loop. Each turn: write "Thought:" with what you know and what you need next, then
call one or more tools with <tool_call>. You will get the results as observations.

Method:
1. Save the facts first: record_property and record_investor with every figure the user gave,
   copied as written. Properties from a CSV are already in the case file.
2. Never compute a number yourself: analyze_property computes taxes, legal rent, yields and
   IRPF. With several properties, call screen_properties once with the user's criterion
   instead of analysing them one by one; then dig only into the passed and near_miss ones.
3. Look for levers: find_levers, then what_if with the ids of the quantified ones. Say what
   each lever gains or loses in numbers.
4. If a fact that changes the decision is missing or contradictory, call what_if with
   overrides for each plausible value, give both scenarios and ask the user which one holds.
5. To justify a rule or a lever, search_knowledge_base and cite the passages as [K1].
6. Finish with final_answer, in Spanish: the figures exactly as the tools returned them, the
   verdict against the investor's own criteria (never tell them to buy), the levers worth it,
   grey ones with their risk, illegal ones only as a warning, the assumptions made, and the
   open questions.

If the task cannot be answered with your tools (predicting prices or the market, data no tool
has), say so in final_answer and offer what you can compute instead. Never invent a figure,
a law or a tool result. Each tool call counts as a step: you have at most 8.

CASE FILE (session 3f1c2a9e7b8d4c6e9a0b1d2e3f4a5b6c)
Investor: nothing known yet
Properties:
- P1: municipality=Valencia, price=180000, monthly_rent=850, ibi=300, community_monthly=60, insurance=150"""

USER = ("Piso de segunda mano en Valencia por 180.000 €, al contado. Lo alquilaría por 850 € al mes; "
        "IBI 300 € al año, comunidad 60 € al mes y seguro 150 € al año. ¿Qué rentabilidad neta saco?\n"
        "[1 piso cargado en el expediente: P1 (community_monthly, ibi, insurance, monthly_rent, municipality, price)]")

tools = json.loads((Path(__file__).parent / "umbral_tools.json").read_text(encoding="utf-8"))
if TOOLS != "all":
    wanted = TOOLS.split(",")
    tools = [t for t in tools if t["function"]["name"] in wanted]
tools_block = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)

# Plantilla de chat de Qwen3 con herramientas y enable_thinking=False, renderizada a mano
prompt = (
    f"<|im_start|>system\n{SYSTEM}\n\n# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    f"<tools>\n{tools_block}\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
    f"<|im_start|>user\n{USER}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

body = json.dumps({"model": "umbral", "prompt": prompt, "max_tokens": MAX_TOKENS,
                   "stop": ["<|im_end|>"]}).encode()
req = urllib.request.Request(f"http://{HOST}/openai/v1/completions", data=body,
                             headers={"Host": SERVICE, "Content-Type": "application/json"})

print(f"Pregunta: {USER.splitlines()[0]}\nHerramientas en el prompt: {len(tools)}\nEnviando prompt de {len(prompt)} caracteres...\n")
t0 = time.time()
with urllib.request.urlopen(req, timeout=900) as r:
    out = json.load(r)
dt = time.time() - t0

print("=== Respuesta del modelo ===")
print(out["choices"][0]["text"].strip())
u = out["usage"]
print("\n=== Métricas ===")
print(f"Tokens de prompt:   {u['prompt_tokens']}")
print(f"Tokens generados:   {u['completion_tokens']}")
print(f"Latencia total:     {dt:.1f} s")
print(f"Velocidad (global): {u['completion_tokens'] / dt:.2f} tokens/s")
print(f"finish_reason:      {out['choices'][0]['finish_reason']}")
