from __future__ import annotations
import json, os, re, time, torch, copy
from argparse import Namespace
from typing import Any, Dict, Tuple
from flask import Flask, request, jsonify, send_from_directory
from utils import MODELS, TEMPLATES, PROMPTS, handle_intent, update_dialogue_state, load_csv, clean_nlg_output, extract_json, normalize_slot_val
from huggingface_hub import InferenceClient

HF_TOKEN = "your_token"
HF_MODEL = MODELS.get("llama3", MODELS[list(MODELS.keys())[0]])

db_path = os.path.join(os.getcwd(), "database")
books = load_csv(os.path.join(db_path, "books.csv"))
studyplan = load_csv(os.path.join(db_path, "studyplan.csv"))
timetable = load_csv(os.path.join(db_path, "timetable.csv"))

DATABASES = {
    "study_plan": studyplan,
    "borrow_book": books,
    "room_available": timetable
}

client = InferenceClient(model=HF_MODEL, token=HF_TOKEN)
app = Flask(__name__, static_folder="hmd_frontend/build", static_url_path="/")

def get_args() -> Namespace:
    return Namespace(
        model_name=HF_MODEL,
        chat_template=TEMPLATES["llama3"],
        device="cuda" if torch.cuda.is_available() else "cpu",
        parallel=False,
        dtype="bf16",
        max_new_tokens = 1024,
    )

args = get_args()
#model, tokenizer = load_model(args)

JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


def gen(prompt: str) -> Tuple[str, float]:
    start = time.time()
    out = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=args.max_new_tokens,
        temperature=0.7,
    )
    return out.choices[0].message["content"].strip(), time.time() - start

def gen_stream(prompt: str):
    stream = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=args.max_new_tokens,
        temperature=0.7,
        stream=True,
    )
    for event in stream:
        if event.choices[0].delta.get("content"):
            yield event.choices[0].delta["content"]

def run_pipeline(
    user_text: str,
    dst: Dict[str, Any],
    prev_nlg_output: str | None = "",
) -> Dict[str, Any]:
    log: Dict[str, Any] = {"user": user_text}
    
    if dst is None:
        dst = {
            "current_intent": None,
            "current_slots": {},
            "history": []
        }
    #--- NLU ---
    inputs_for_nlu = {"text_nlu": user_text, "DST": dst}
    nlu_text = args.chat_template.format(PROMPTS["NLU"], inputs_for_nlu)
    nlu_output, nlu_s = gen(nlu_text)
    log["NLU_raw"] = nlu_output
    try:
        nlu_data = extract_json(str(nlu_output))
    except json.JSONDecodeError:
        nlu_data = {"intent": "unknown", "slots": {}}
        
    log["NLU"] = nlu_data

    #Spot incoherence
    incoherence = False
    bad_slot = None
    for my_slot, dst_val in dst.get("current_slots", {}).items():
        dst_norm = normalize_slot_val(dst_val)
        nlu_norm = normalize_slot_val(nlu_data.get("slots", {}).get(my_slot))
        if dst_norm is not None and nlu_norm is not None and dst_norm != nlu_norm:
            incoherence = True
            bad_slot = my_slot
            break
    log["incoherence"] = incoherence
    log["bad_slot"] = bad_slot

    #Handle intent
    search_result, slots = handle_intent(nlu_data, DATABASES, incoherence, bad_slot)
    log["search_result"] = search_result
    log["slots"] = slots
    print(f"NLU: {nlu_data}")

    #Update DST
    try:
        update_dialogue_state(dst, nlu_data, user_text, prev_nlg_output or "")
    except Exception:
        pass
    log["DST"] = dst

    new_dst = copy.deepcopy(dst)
    print(f"DST: {dst}")
    new_dst.pop("history", None)
    print(f"Search result: {search_result}")
    
    #--- DM ---
    if isinstance(search_result, list) and len(search_result) > 0:
        result_text = json.dumps(search_result[0])
    else:
        result_text = search_result

    inputs_for_dm = {"slots": slots, "DST": new_dst}
    dm_text = args.chat_template.format(PROMPTS["DM"], inputs_for_dm)
    dm_output, dm_s = gen(dm_text)
    log["DM_raw"] = dm_output
        
    log["DM"] = dm_output
    print(f"DM: {dm_output}")
    
    #--- NLG ---
    nlg_context = {
        "DM": dm_output,   
        "Context": new_dst,
        "db_result": result_text,
    }
    nlg_text = args.chat_template.format(PROMPTS["NLG"], nlg_context)
    nlg_output, nlg_s = gen(nlg_text)
    nlg_output = clean_nlg_output(nlg_output)

    log["NLG"] = nlg_output
    log["timing_ms"] = {
        "NLU": round(nlu_s * 1000, 2),
        "DM": round(dm_s * 1000, 2),
        "NLG": round(nlg_s * 1000, 2),
    }
    return log

@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/")
def index():
    build_dir = app.static_folder
    index_path = os.path.join(build_dir, "index.html")
    if os.path.exists(index_path):
        return send_from_directory(build_dir, "index.html")
    return "Model API is running. POST to /generate", 200

@app.route("/generate", methods=["POST"])
def generate_route():
    if not request.is_json:
        return jsonify({"error": "Expected application/json"}), 400
    body = request.get_json(silent=True) or {}

    user_input = (body.get("user_input") or "").strip()
    if not user_input:
        return jsonify({"error": "No user_input provided"}), 400
    
    dst = body.get("dst") or {}
    dst.setdefault("current_intent", None)
    dst.setdefault("current_slots", {})
    dst.setdefault("history", [])
    prev_nlg = body.get("prev_nlg") or ""

    try:
        result = run_pipeline(
            user_text=user_input,
            dst=dst,
            prev_nlg_output=prev_nlg,
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000, threaded=True, use_reloader=False)
