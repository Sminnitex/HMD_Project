import argparse
from argparse import Namespace
import torch, json, os, copy
from utils import load_model, generate, MODELS, TEMPLATES, PROMPTS, load_csv, handle_intent, extract_json, clean_nlg_output, intent_accuracy, slot_f1_score, action_accuracy, compute_bleu, compute_perplexity, update_dialogue_state, normalize_slot_val


def get_args() -> Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m query_model",
        description="Query a specific model with a given input.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--model_name",
        "-m",
        type=str,
        default="llama3",
        choices=list(MODELS.keys()),
        help="The model to query.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="The device to use for the model.",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Split the model across multiple devices.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["f32", "bf16"],
        default="bf16",
        help="The data type to use for the model.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="The maximum sequence length to use for the model.",
    )
    
    parser.add_argument(
    "--machine_input",
    type=str,
    required=False,
    help="The user input to be processed by the model.",
)

    parsed_args = parser.parse_args()
    parsed_args.chat_template = TEMPLATES[parsed_args.model_name]
    parsed_args.model_name = MODELS[parsed_args.model_name]

    return parsed_args

def main():
    args = get_args()
    model, tokenizer = load_model(args)
    db_path = os.path.join(os.getcwd(), "hmd_marzola_resources", "database")
    books = load_csv(os.path.join(db_path, "books.csv"))
    studyplan = load_csv(os.path.join(db_path, "studyplan.csv"))
    timetable = load_csv(os.path.join(db_path, "timetable.csv"))
    ground_truth = load_csv(os.path.join(db_path, "ground_truths.csv"))
    
    databases = {
    "study_plan": studyplan,
    "borrow_book": books,
    "room_available": timetable}
    
    dst = {"current_intent": None,
           "current_slots": {},
           "history": []
           }
    
    total_nlu_acc, total_slot_f1, total_dm_acc, total_bleu, total_perplexity = 0, 0, 0, 0, 0
    num_turns = 75
    nlg_output = None

    #get the NLU output
    for turn in range(num_turns):
        print(f"\n--- Turn {turn + 1} ---")
        
        #Simulate user 
        user_text = ground_truth["user_input"][turn]
        print(f"User: {user_text}")
        
        #NLU part
        inputs_for_nlu = {"text_nlu": user_text, "DST": dst}
        nlu_text = args.chat_template.format(PROMPTS["NLU"], inputs_for_nlu)
        nlu_input = tokenizer(nlu_text, return_tensors="pt").to(model.device)
        nlu_output = generate(model, nlu_input, tokenizer, args)
        print(f"NLU: {nlu_output}")

        #Optional Pre-Processing for DM
        nlu_output = nlu_output.strip()

        try:
            nlu_data = extract_json(str(nlu_output))
        except json.JSONDecodeError:
            nlu_data = {"intent": "unknown", "slots": {}}
            
        #Spot incoherence
        incoherence = False
        bad_slot = None
        for my_slot, dst_val in dst["current_slots"].items():
            dst_norm = normalize_slot_val(dst_val)
            nlu_norm = normalize_slot_val(nlu_data["slots"].get(my_slot))
            if dst_norm is not None and nlu_norm is not None and dst_norm != nlu_norm:
                incoherence = True
                bad_slot = my_slot
                break
            
        search_result, slots = handle_intent(nlu_data, databases, incoherence, bad_slot)
        pred_intent, pred_slots = nlu_data["intent"], nlu_data["slots"]
        true_intent, true_slots = ground_truth["intent"][turn], json.loads(ground_truth["slots"][turn])
        nlu_acc = intent_accuracy(pred_intent, true_intent)
        slot_f1 = slot_f1_score(pred_slots, true_slots)
        
        total_nlu_acc += nlu_acc
        total_slot_f1 += slot_f1
        print(f"NLU Accuracy: {nlu_acc}, Slot F1: {slot_f1}")
        
        update_dialogue_state(dst, nlu_data, user_text, nlg_output)
        print(f"DST: {dst}")
        new_dst = copy.deepcopy(dst)
        new_dst.pop("history", None)
        
        #DM part
        if isinstance(search_result, list) and len(search_result) > 0:
            result_text = json.dumps(search_result[0])  # Use the first match
        else:
            result_text = search_result
            
        inputs_for_dm = {"slots": slots, "DST": new_dst}        
        dm_text = args.chat_template.format(PROMPTS["DM"], inputs_for_dm)
        dm_input = tokenizer(dm_text, return_tensors="pt").to(model.device)
        dm_output = generate(model, dm_input, tokenizer, args)
        
        print(f"DM: {dm_output}")
        
        try:
            dm_data = extract_json(str(dm_output))
        except json.JSONDecodeError:
            dm_data = {"intent": "unknown", "slots": {}}
        
        dm_acc = action_accuracy(dm_data, ground_truth["dm_action"][turn])
        total_dm_acc += dm_acc
        print(f"DM Accuracy: {dm_acc}")
        
        #NLG part
        nlg_context = {"DM": dm_output,
                       "Context": new_dst,
                       "db_result": result_text}
        nlg_text = args.chat_template.format(PROMPTS["NLG"], nlg_context)
        nlg_input = tokenizer(nlg_text, return_tensors="pt").to(model.device)
        nlg_output = generate(model, nlg_input, tokenizer, args)

        clean_nlg = clean_nlg_output(nlg_output)
        print(f"NOISY NLG: {nlg_output}")
        print(f"NLG: {clean_nlg}")
        
        bleu_score = compute_bleu(clean_nlg, ground_truth["nlg_response"][turn])
        perplexity = compute_perplexity(clean_nlg, model, tokenizer)
        
        total_bleu += bleu_score
        total_perplexity += perplexity
        print(f"NLG BLEU: {bleu_score}, Perplexity: {perplexity}")
        
    print("\nDialogue finished.")
    print("\n--- Evaluation Summary ---")
    print(f"NLU Intent Accuracy: {total_nlu_acc / num_turns:.3f}")
    print(f"NLU Slot F1-score: {total_slot_f1 / num_turns:.3f}")
    print(f"DM Action Accuracy: {total_dm_acc / num_turns:.3f}")
    print(f"NLG BLEU Score: {total_bleu / num_turns:.3f}")
    print(f"NLG Perplexity: {total_perplexity / num_turns:.3f}")

if __name__ == "__main__":
    main()
