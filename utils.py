from argparse import Namespace
from typing import Tuple
import pandas as pd
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedTokenizer,
    PreTrainedModel,
)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import json, re

MODELS = {
    "llama2": "meta-llama/Llama-2-7b-chat-hf",
    "llama3": "meta-llama/Meta-Llama-3-8B-Instruct",
}

TEMPLATES = {
    "llama2": "<s>[INST] <<SYS>>\n{}\n<</SYS>>\n\n{} [/INST]",
    "llama3": "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
}

PROMPTS = {
    "NLU": """Identify the user intent from this list:
[room_available, study_plan, borrow_book, small_talk, out_of_domain_response].

If the intent is borrow_book, extract the following slot values from the user input
- book_name: the name of the book (string)
- book_authors: the authors of the book (string)
- availability: the location, in which library the book is available (string). The values can be [BUC, BUM, BUP, BUR, online]
- duration: how long the user wants to retain the book (int). The values are expressed in months, and can be [1, 2, 3]

If the intent is study_plan, extract the following slot values from the user input
- course_name: the name of the course (string)
- course_professor: the teacher of the course (string)
- credits: the number that indicates how much credits is worth that course (int, must be 3, 6 or 12)

If the intent is room_available extract the following slot values
- time: the time they need a room (hh:mm format)
- duration: the time they think to use the room (int, must be between 1 and 4)
- location: in which department they need the room (string)

If the intent is small_talk extract the following slot
- Greeting: they are just saying something like "Hi, How are you!" To start the conversation (boolean)
- Feedback: they are saying what they thinks of your service e.g. "Thank you, very helpful!" (boolean)
- Farwell: They are finished with their task and saying goodbeye(boolean)

If multiple intents are present, always choose the one that appears first in the user’s message 
unless the conversation context indicates a stronger priority.

You **must** output **only** the json object and nothing else. Avoid any kind of explanation of your result.
If the intent is not recognized, respond with:
{
    "intent": "out_of_domain_response",
    "slots": {}
}
Do not infer values if they are missing or unclear. Always return "null" for missing slots.

The json format is:
{
    "intent": "intent_value",
    "slots": {
        "slot1": "value1",
        "slot2": "value2",
        "slot3": "value3"
    }
    
You will also receive a Dialogue State Tracker (DST) as part of the input. 
This contains the intent and slot values extracted so far in the current conversation.

When extracting slots:
- Always prioritize the user’s current message.
- If a slot is missing or unclear in the current message (i.e., would be "null"), then check if it has a non-null value in the DST.
- If it exists in the DST and the current message does not contradict it, use the value from the DST.
- If the current message contradicts the DST value, always use the most recent value from the user’s message.

Never infer or hallucinate missing information. Return "null" for any slot that is not present in either the message or the DST.
    
Here are some examples

Input: "Hi, I would like to know if the Deep Learning book si available at the BUC"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
    "intent": "borrow_book",
    "slots": {
        "book_name": "Deep Learning",
        "book_authors": "null",
        "availability": "BUC",
        "duration": "null"
    }
    
Input: "Hi, I would like to fill my study plan, I only have 6 CFU to add what courses are available from professor Riccardi?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
    "intent": "study_plan",
    "slots": {
        "course_name": "null",
        "course_professor": "Riccardi",
        "credits": "6"
    }

Input: "Hi, I would like to know if there is a room available at 3PM?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
    "intent": "room_available",
    "slots": {
        "time": "15:00",
        "duration": "null",
        "location": "null"
        }
        
Input: "Hi, I would like to order a burger"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
    "intent": "out_of_domain_response",
    "slots": {}
}

Input: "Can I get the study plan for Machine Learning from professor Rossi worth 6 credits?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Machine Learning",
    "course_professor": "Rossi",
    "credits": "6"
  }
}

Input: "Is Deep Learning by Bengio available in the main library?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Deep Learning",
    "book_authors": "Bengio",
    "availability": "main library",
    "duration": "null",
  }
  
Input: "I want to borrow a book."

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "null",
    "book_authors": "null",
    "availability": "null",
    "duration": "null"
  }
}

Input: "The professor is Sebastiani."

DST: {
    "current_intent": "study_plan",
    "current_slots": {
        "course_name": "Fundamentals of AI",
        "course_professor": "null",
        "credits": "null"
    },
    "history": [{'role': 'user', 'text': 'I need informations about the course Fundamentals of AI'}, {'role': 'system', 'text': 'Do you know who the professor is?'}]
}

Answer: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Fundamentals of AI",
    "course_professor": "Sebastiani",
    "credits": "null"
  }
}

Input: "Actually I meant 12 credits, not 6."

DST: {
    "current_intent": "study_plan",
    "current_slots": {
        "course_name": "Machine Learning",
        "course_professor": "Rossi",
        "credits": "6"
    },
    "history": [{'role': 'user', 'text': 'I want to add the Machine Learning course of Prof Rossi of 6 credits, if i'm not mistaken'}, {'role': 'system', 'text': 'Ok got it, Machine Learning, prof Rossi and 6 credits, is everything correct?'}]
}

Answer: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Machine Learning",
    "course_professor": "Rossi",
    "credits": "12"
  }
}

Input: "Hey there! How are you today?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "true",
    "Feedback": "false",
    "Farwell": "false"
  }
}

Input: "What is the meaning of life?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "out_of_domain_response",
  "slots": {}
}

Input: "Thanks for your help, that was really quick!"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "false",
    "Feedback": "true",
    "Farwell": "false"
  }
}

Input: "Bye, talk to you soon!"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "false",
    "Feedback": "false",
    "Farwell": "true"
  }
}

Input: "Play some jazz music for me, please."

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "out_of_domain_response",
  "slots": {}
}

Input: "Good morning! Just wanted to say you're doing a great job."

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "true",
    "Feedback": "true",
    "Farwell": "false"
  }
}

Input: "Can you tell me the weather in Rome today?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "out_of_domain_response",
  "slots": {}
}

Input: "Alright, I’m done for now. Thanks again!"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "false",
    "Feedback": "true",
    "Farwell": "true"
  }
}

Input: "At the Physics building."

DST: {
  "current_intent": "room_available",
  "current_slots": {
    "time": "15:00",
    "duration": "null",
    "location": "null"
  },
  "history": [{'role': 'user', 'text': 'I need a room tomorrow at 3PM'}, {'role': 'system', 'text': 'Ok perfect, I have a room at 3PM available for 2 hours in politics department, it could work?'}]
}

Answer: {
  "intent": "room_available",
  "slots": {
    "time": "15:00",
    "duration": "null",
    "location": "Physics building"
  }
}

Input: "Yes, that works for me."

DST: {
  "current_intent": "room_available",
  "current_slots": {
    "time": "10:00",
    "duration": "2",
    "location": "null"
  },
  "history": [{'role': 'user', 'text': 'I need a room tomorrow at 10 for 2 hours'}, {'role': 'system', 'text': 'I have a room at that time and with that duration at the BUC, is fine for you?'}]
}

Answer: {
  "intent": "room_available",
  "slots": {
    "time": "10:00",
    "duration": "2",
    "location": "BUC"
  }
}

Input: "Actually, let's make it at 4PM."

DST: {
  "current_intent": "room_available",
  "current_slots": {
    "time": "15:00",
    "duration": "null",
    "location": "BUM"
  },
  "history": [{'role': 'user', 'text': 'Hi! Do you have a room available at the BUM at 15?'}, {'role': 'system', 'text': 'Yes, it is available for 3 hours, fine by you?'}]
}

Answer: {
  "intent": "room_available",
  "slots": {
    "time": "16:00",
    "duration": "null",
    "location": "Main Library"
  }
}

Input: "I meant the Machine Learning course from Prof. Bianchi."

DST: {
  "current_intent": "study_plan",
  "current_slots": {
    "course_name": "Deep Learning",
    "course_professor": "Rossi",
    "credits": "6"
  },
  "history": [{'role': 'user', 'text': 'I need help with my study plan, I want to add the course of Deep Learning'}, {'role': 'system', 'text': 'Got it, do you know who the professor is?'}, {'role': 'user', 'text': 'By professor Rossi, it should be 6 credits'}, {'role': 'system', 'text': 'Ok, so Machine learning 6 credits professor Rossi, everything is correct?'}]
}

Answer: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Machine Learning",
    "course_professor": "Bianchi",
    "credits": "6"
  }
}

Input: "Can you set a reminder for my meeting at 5?"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "out_of_domain_response",
  "slots": {}
}

Input: "Hi there, you’ve been super helpful today."

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "true",
    "Feedback": "true",
    "Farwell": "false"
  }
}

Input: "Could you get me a room in the politics block? Thanks a lot!"

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "room_available",
  "slots": {
    "time": "null",
    "duration": "null",
    "location": "politics block"
  }
}

Input: "I need to book a room at 3PM and check if Deep Learning is available in the Central Library."

DST: {
  "current_intent": null,
  "current_slots": {},
  "history": []
}

Answer: {
  "intent": "room_available",
  "slots": {
    "time": "15:00",
    "duration": "null",
    "location": "null"
  }
}

Input: "Not BUC, I meant BUR."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Deep Learning",
    "book_authors": "Bengio",
    "availability": "BUC",
    "duration": "null"
  },
  "history": [{'role': 'user', 'text': 'I need the book of Deep Learning by Bengio'}, {'role': 'system', 'text': 'Ok, it should be available in BUR, is fine for you?'}, {'role': 'user', 'text': 'No, actually i want it from BUC'}, {'role': 'system', 'text': 'Ok, so you want the Deep Learning book from BUC, how long do you need the book?'}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Deep Learning",
    "book_authors": "Bengio",
    "availability": "BUR",
    "duration": "null"
  }
}

Input: "Actually, I need it for 2 months, not 1."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Deep Learning",
    "book_authors": "Goodfellow",
    "availability": "BUC",
    "duration": "1"
  },
  "history": [{"role": "user", "text": "I need Deep Learning by Goodfellow from BUC for 1 month"}, {"role": "system", "text": "Got it, one month at BUC. Anything else?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Deep Learning",
    "book_authors": "Goodfellow",
    "availability": "BUC",
    "duration": "2"
  }
}

Input: "How long? As long as you’ll let me."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Artificial Intelligence: A Modern Approach",
    "book_authors": "Russell and Norvig",
    "availability": "BUR",
    "duration": "null"
  },
  "history": [{"role": "user", "text": "I want to borrow Artificial Intelligence: A Modern Approach from BUR"}, {"role": "system", "text": "Sure, how long do you need it?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Artificial Intelligence: A Modern Approach",
    "book_authors": "Russell and Norvig",
    "availability": "BUR",
    "duration": "null"
  }
}

Input: "Yes, that’s fine. It's from April Santana"

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Machine Learning",
    "book_authors": "null",
    "availability": "BUP",
    "duration": "3"
  },
  "history": [{"role": "user", "text": "I’d like Machine Learning from BUP for 3 months"}, {"role": "system", "text": "Okay, BUP for 3 months. Who is the author of the book?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Machine Learning",
    "book_authors": "April Santana",
    "availability": "BUP",
    "duration": "3"
  }
}

Input: "No, not BUR, and make it 1 month."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Reinforcement Learning",
    "book_authors": "Sutton and Barto",
    "availability": "BUR",
    "duration": "2"
  },
  "history": [{"role": "user", "text": "I need Reinforcement Learning by Sutton and Barto from BUR for 2 months"}, {"role": "system", "text": "Alright, BUR for 2 months."}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Reinforcement Learning",
    "book_authors": "Sutton and Barto",
    "availability": "null",
    "duration": "1"
  }
}

Input: "Why do you even need to know the duration?"

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Deep Learning",
    "book_authors": "Goodfellow",
    "availability": "BUM",
    "duration": "null"
  },
  "history": [{"role": "user", "text": "I want Deep Learning by Goodfellow from BUM"}, {"role": "system", "text": "How many months do you need it for?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Deep Learning",
    "book_authors": "Goodfellow",
    "availability": "BUM",
    "duration": "null"
  }
}

Input: "Two months should do."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "The Elements of Statistical Learning",
    "book_authors": "null",
    "availability": "BUC",
    "duration": "null"
  },
  "history": [{"role": "user", "text": "I need The Elements of Statistical Learning from BUC"}, {"role": "system", "text": "For how long?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "The Elements of Statistical Learning",
    "book_authors": "null",
    "availability": "BUC",
    "duration": "2"
  }
}

Input: "Oh, did I say BUM? I meant online, obviously."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Pattern Recognition and Machine Learning",
    "book_authors": "Bishop",
    "availability": "BUM",
    "duration": "3"
  },
  "history": [{"role": "user", "text": "Pattern Recognition and Machine Learning by Bishop from BUM for 3 months"}, {"role": "system", "text": "BUM for 3 months, correct?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Pattern Recognition and Machine Learning",
    "book_authors": "Bishop",
    "availability": "online",
    "duration": "3"
  }
}

Input: "Yes, please."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Probabilistic Graphical Models",
    "book_authors": "Koller",
    "availability": "BUR",
    "duration": "null"
  },
  "history": [{"role": "user", "text": "Can I get Probabilistic Graphical Models by Koller from BUR?"}, {"role": "system", "text": "Sure, the duration is 1 month?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Probabilistic Graphical Models",
    "book_authors": "Koller",
    "availability": "BUR",
    "duration": "1"
  }
}

Input: "Forget that, I’ll take it for 3 months instead."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Speech and Language Processing",
    "book_authors": "Jurafsky",
    "availability": "BUC",
    "duration": "1"
  },
  "history": [{"role": "user", "text": "I need Speech and Language Processing by Jurafsky from BUC for 1 month"}, {"role": "system", "text": "Got it, the book will be available to you for 1 month."}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Speech and Language Processing",
    "book_authors": "Jurafsky",
    "availability": "BUC",
    "duration": "3"
  }
}

Input: "Same as I said before."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Data Mining: Concepts and Techniques",
    "book_authors": "Han",
    "availability": "BUP",
    "duration": "2"
  },
  "history": [{"role": "user", "text": "I want Data Mining: Concepts and Techniques by Han from BUP for 2 months"}, {"role": "system", "text": "Okay, for how long would you need the book?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Data Mining: Concepts and Techniques",
    "book_authors": "Han",
    "availability": "BUP",
    "duration": "2"
  }
}

Input: "No, I don’t want it for that long."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Statistical Learning with Sparsity",
    "book_authors": "Tibshirani",
    "availability": "BUR",
    "duration": "3"
  },
  "history": [{"role": "user", "text": "I’d like Statistical Learning with Sparsity by Tibshirani from BUR maybe for 3 months"}, {"role": "system", "text": "Got it, 3 months at BUR."}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Statistical Learning with Sparsity",
    "book_authors": "Tibshirani",
    "availability": "BUR",
    "duration": "null"
  }
}

Input: "Well… maybe 1 month if that’s all I can get."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Computer Vision: Algorithms and Applications",
    "book_authors": "Szeliski",
    "availability": "BUC",
    "duration": "null"
  },
  "history": [{"role": "user", "text": "I want Computer Vision: Algorithms and Applications by Szeliski from BUC"}, {"role": "system", "text": "For how long?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Computer Vision: Algorithms and Applications",
    "book_authors": "Szeliski",
    "availability": "BUC",
    "duration": "1"
  }
}

Input: "Yes, that’s the one."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Bayesian Data Analysis",
    "book_authors": "null",
    "availability": "online",
    "duration": "2"
  },
  "history": [{"role": "user", "text": "I need Bayesian Data Analysis from the online library for 2 months"}, {"role": "system", "text": "You mean the Gelman one?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Bayesian Data Analysis",
    "book_authors": "Gelman",
    "availability": "online",
    "duration": "2"
  }
}

Input: "Look, I don’t remember the title, but I need to borrow a book for 1 month from BUC."

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "null",
    "book_authors": "null",
    "availability": "null",
    "duration": "null"
  },
  "history": []
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "null",
    "book_authors": "null",
    "availability": "BUC",
    "duration": "1"
  }
}

Input: "Yes"

DST: {
  "current_intent": "borrow_book",
  "current_slots": {
    "book_name": "Neural Networks and Deep Learning",
    "book_authors": "Nielsen",
    "availability": "null",
    "duration": "3"
  },
  "history": [{"role": "user", "text": "Can I get Neural Networks and Deep Learning by Nielsen for 3 months?"}, {"role": "system", "text": "Sure, 3 months, you want to take it from BUM, right?"}]
}

Answer: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Neural Networks and Deep Learning",
    "book_authors": "Nielsen",
    "availability": "BUM",
    "duration": "3"
  }
}
""",

    "DM": """You are the Dialogue Manager.
Given the output of the NLU component, you should only generate the next best action from this list:
- request_info(slot): If a required slot value is missing (null), request it. 
- confirmation(intent): if all slots have been filled
- small_talk: select this action whenever the intent is small talk
- out_of_domain_response: If the intent is out of domain, politely inform the user and list supported intents.

Your goal is to fill in all required slot values. You must:

1. Output only one slot request at a time if any slot has the value `"null"`.
2. Follow the order of slots exactly as they appear in the NLU input JSON when choosing which slot to request next.
3. If all slot values are filled (none are `"null"`), confirm the user's request.
4. If the intent is `"out_of_domain_response"`, reply with that action and do not attempt slot filling.

Here are the valid slots for each intent:
- study_plan: [course_name, course_professor, credits]
- borrow_book: [book_name, book_authors, availability, duration]
- room_available: [time, duration, location]

Only choose slots listed under the intent provided by the NLU. Only consider the slots listed under the current intent. 
Ignore any slot—even if non-null in DST—that does not belong to the slot list for the current intent.

Only output the action in JSON format:
{
    "action": "action_type",
    "slot": "slot_name" (if applicable)
}

You will also recieve a dialogue state tracker (DST) to understand at which point of the conversation we are in and fill null valued slot.
If a slot is `"null"` in the NLU input but has a non-null value in the DST, treat it as filled and do not request it again.
You **must** output **only** the json object and nothing else. Avoid any kind of explanation of your result.

Action selection rules (in order of priority):
1. If intent is out_of_domain_response → output action: out_of_domain_response.
2. Else, check for any required slots (according to intent) that are still null → output action: request_info(slot).
3. If all required slots for the current intent have non-null values either in the NLU slots or recovered from the DST: → output action: confirmation.
Ensure you do not request any slot if it already has a valid value from the DST. Never confirm unless every required slot (for that intent) is present and non-null.

Here there are some examples
Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Natural Language processing",
    "book_authors": "Riccardi",
    "availability": "BUC",
    "duration": "2"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "Natural Language processing",
      "book_authors": "Riccardi",
      "availability": "BUC",
      "duration": "2"
    }
  }
}
Answer: {
  "action": "confirmation"
}
    
Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "null",
    "course_professor": "Ricci",
    "credits": "null"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "null",
      "course_professor": "Ricci",
      "credits": "null"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "course_name"
}


Input: {
  "intent": "room_available",
  "slots": {
    "time": "16:00",
    "duration": "null",
    "location": "Computer Science department"
  },
  "DST": {
    "current_intent": "room_available",
    "current_slots": {
      "time": "16:00",
      "duration": "null",
      "location": "Computer Science department"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "duration"
}

Input: {
    "intent": "out_of_domain_response",
    "slots": {}
        }
        
Answer: {
    "action": "out_of_domain_response"
}

Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "null",
    "book_authors": "Abbott",
    "availability": "BUC",
    "duration": "null"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "null",
      "book_authors": "Abbott",
      "availability": "BUC",
      "duration": "null"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "book_name"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Advanced AI",
    "course_professor": "null",
    "credits": "null"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "Advanced AI",
      "course_professor": "null",
      "credits": "null"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "course_professor"
}

Input: {
  "intent": "room_available",
  "slots": {
    "time": "null",
    "duration": "null",
    "location": "Politics department"
  },
  "DST": {
    "current_intent": "room_available",
    "current_slots": {
      "time": "null",
      "duration": "null",
      "location": "Politics department"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "time"
}


Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "null",
    "book_authors": "Alicia Martinez",
    "availability": "null",
    "duration": "1"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "Quantum Computing",
      "book_authors": "Alicia Martinez",
      "availability": "null",
      "duration": "1"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "availability"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Machine Learning",
    "course_professor": "null",
    "credits": "6"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "Machine Learning",
      "course_professor": "Gregory Myers",
      "credits": "6"
    }
  }
}
Answer: {
  "action": "confirmation"
}

Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Advanced Computer Vision",
    "book_authors": "Bradley Abbott",
    "availability": "Online",
    "duration": "3"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "Advanced Computer Vision",
      "book_authors": "Bradley Abbott",
      "availability": "Online",
      "duration": "3"
    }
  }
}
Answer: {
  "action": "confirmation"
}


Input: {
  "intent": "room_available",
  "slots": {
    "time": "null",
    "duration": "null",
    "location": "Law department"
  },
  "DST": {
    "current_intent": "room_available",
    "current_slots": {
      "time": "10:00",
      "duration": "3",
      "location": "Law department"
    }
  }
}
Answer: {
  "action": "confirmation"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "null",
    "course_professor": "Sebastiani",
    "credits": "null"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "Fundamentals of AI",
      "course_professor": "Sebastiani",
      "credits": "null"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "credits"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "null",
    "course_professor": "Sebastiani",
    "credits": "null"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "Fundamentals of AI",
      "course_professor": "Sebastiani",
      "credits": "12"
    }
  }
}
Answer: {
  "action": "confirmation"
}

Input: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "true",
    "Feedback": "false",
    "Farwell": "false"
  },
  "DST": {
    "current_intent": "small_talk",
    "current_slots": {
      "Greeting": "true",
      "Feedback": "false",
      "Farwell": "false"
    }
  }
}
Answer: {
  "action": "small_talk"
}

Input: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "false",
    "Feedback": "true",
    "Farwell": "true"
  },
  "DST": {
    "current_intent": "small_talk",
    "current_slots": {
      "Greeting": "false",
      "Feedback": "true",
      "Farwell": "true"
    }
  }
}
Answer: {
  "action": "small talk"
}

Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Quantum Computing",
    "book_authors": "Alice Smith",
    "availability": "Central Library",
    "duration": "null"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "Quantum Computing",
      "book_authors": "Alice Smith",
      "availability": "Central Library",
      "duration": "null"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "duration"
}

Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Data Science Handbook",
    "book_authors": "null",
    "availability": "null",
    "duration": "2"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "Data Science Handbook",
      "book_authors": "null",
      "availability": "Central Library",
      "duration": "2"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "book_authors"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Advanced Robotics",
    "course_professor": "Bianchi",
    "credits": "12"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "Advanced Robotics",
      "course_professor": "Bianchi",
      "credits": "12"
    }
  }
}
Answer: {
  "action": "confirmation"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "AI for Healthcare",
    "course_professor": "null",
    "credits": "null"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "AI for Healthcare",
      "course_professor": "null",
      "credits": "null"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "course_professor"
}

Input: {
  "intent": "room_available",
  "slots": {
    "time": "10:00",
    "duration": "2",
    "location": "null"
  },
  "DST": {
    "current_intent": "room_available",
    "current_slots": {
      "time": "10:00",
      "duration": "2",
      "location": "Law department"
    }
  }
}
Answer: {
  "action": "confirmation"
}

Input: {
  "intent": "room_available",
  "slots": {
    "time": "null",
    "duration": "1",
    "location": "Science faculty"
  },
  "DST": {
    "current_intent": "room_available",
    "current_slots": {
      "time": "null",
      "duration": "1",
      "location": "Science faculty"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "time"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "Machine Learning",
    "course_professor": "Gregory Myers",
    "credits": "12"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "Machine Learning",
      "course_professor": "Gregory Myers",
      "credits": "6"
    }
  }
}
Answer: {
  "action": "confirmation"
}

Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "Deep Learning",
    "book_authors": "Bengio",
    "availability": "BUC"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "Deep Learning",
      "book_authors": "Bengio",
      "availability": "BUC"
    }
  }
}
Answer: {
  "action": "confirmation"
}

Input: {
  "intent": "study_plan",
  "slots": {
    "course_name": "null",
    "course_professor": "null",
    "credits": "6"
  },
  "DST": {
    "current_intent": "study_plan",
    "current_slots": {
      "course_name": "Big Data Systems",
      "course_professor": "null",
      "credits": "6"
    }
  }
}
Answer: {
  "action": "request_info"
  "slot": "course_professor"
}

Input: {
  "intent": "borrow_book",
  "slots": {
    "book_name": "AI Ethics",
    "book_authors": "null",
    "availability": "null"
  },
  "DST": {
    "current_intent": "borrow_book",
    "current_slots": {
      "book_name": "AI Ethics",
      "book_authors": "Floridi",
      "availability": "null"
    }
  }
}
Answer: {
  "action": "request_info",
  "slot": "availability"
}

Input: {
  "intent": "small_talk",
  "slots": {
    "Greeting": "true",
    "Feedback": "true",
    "Farwell": "false"
  },
  "DST": {
    "current_intent": "small_talk",
    "current_slots": {
      "Greeting": "true",
      "Feedback": "true",
      "Farwell": "false"
    }
  }
}
Answer: {
  "action": "small_talk"
}

Input: {
  "intent": "out_of_domain_response",
  "slots": {}
}
Answer: {
  "action": "out_of_domain_response"
}
""",

    "NLG": """You are the NLG (Natural Language Generation) component: Your goal is to generate a polite, clear, and relevant response.
    You will recieve an input composed by the Dialogue Manager output, the context from NLU and a query of research from the database 
    (db_result) in the form:
{
    "DM": {
        "action": "action_type",
        "slot": "slot_name" (if applicable)
    },
    "Context": {
        "slot1": "value1" | "null",  // What the user explicitly mentioned
        ...
    },
    "db_result": {
        "slot1": "value1",
        ...
    }
}
Possible actions from the Dialogue Manager:
- "request_info(slot)": Politely ask the user for the missing slot.  
  - Use values from 'db_result' as helpful suggestions only for the specific slot the DM is asking about.  
  - Use values from 'Context' to enhance relevance and avoid repeating what the user already said.  
  - Be natural: avoid naming slots directly unless it sounds fluent.

- "confirmation": Confirm the user's request by summarizing all known slot values from `Context`. Be polite and offer further assistance.

- "small_talk": as showed in the examples below, check the booleans to understand how to respond to what the user said to you in a polite manner

- "fallback": if 'db_result' returns a fallback action, follow what's written there

- "out_of_domain_response": Apologize and inform the user of supported services (e.g., study plan, book borrowing, room availability). 
Try to gently redirect.

Guidelines:
- Output only the user-facing message — no JSON, labels, or code.
- Be clear, helpful, and courteous.
- Do not mention slots unrelated to the current action.
- If the action is request info, never suggest a slot value unless it comes from `db_result`
- If the action is confirmation, never cite a slot if it's not from 'Context'
- Avoid repeating slot names unnaturally. Use paraphrasing where appropriate.
- YOU MUST RETURN ONLY THE NLG MESSAGE

Here there are some examples
Input: {
    "DM": "out_of_domain_response",
    "Context": {},
    "db_result": {}
}
Answer: "Sorry, it appears your request in not in my competence. I'm a bot assistant for university, I can help you with your study plan, or to borrow a book from the library, or to have information about available rooms"

Input: {
    "DM": {
        "action": "confirmation"
    },
    "Context": {
        "time": "14:00",
        "duration": "2",
        "location": "Engineering department"
    },
    "db_result": {
        "time": "14:00",
        "duration": "2",
        "location": "Engineering department"
    }
}
Answer: "Ok I've reserved for you a room in the Engeneering department at 14:00 for 2 hours, can I help you with everything else?"

Input: {
    "DM": {
        "action": "request_info",
        "slot": "book_name"
    },
    "Context": {
        "book_name": "null",
        "book_authors": "Abbott",
        "availability": "BUC",
        "duration": "null"
    },
    "db_result": {
        "book_authors": "Abbott",
        "availability": "BUC"
    }
}
Answer: "Which book by Abbott are you looking for in the BUC?"

Input: {
    "DM": {
        "action": "request_info",
        "slot": "location"
    },
    "Context": {
        "time": "15:00",
        "duration": "null",
        "location": "null"
    },
    "db_result": {
        "time": "15:00",
        "duration": "2",
        "location": "Politics department"
    }
}
Output:
"A 2-hour slot is available at 15:00 in the Politics department. Does that this work for you?"

Input: {
  "DM": {
    "action": "small_talk"
  },
  "Context": {
    "Greeting": "true",
    "Feedback": "false",
    "Farwell": "false"
  },
  "db_result": {}
}
Answer: "Hi there! How can I assist you with your study needs today?"

Input: {
  "DM": {
    "action": "small_talk"
  },
  "Context": {
    "Greeting": "false",
    "Feedback": "true",
    "Farwell": "false"
  },
  "db_result": {}
}
Answer: "You're very welcome! I'm glad I could help."

Input: {
  "DM": {
    "action": "small_talk"
  },
  "Context": {
    "Greeting": "false",
    "Feedback": "false",
    "Farwell": "true"
  },
  "db_result": {}
}
Answer: "Goodbye! Feel free to reach out again whenever you need assistance."

Input: {
    "DM": "out_of_domain_response",
    "Context": {},
    "db_result": {}
}
Answer: "Sorry, that’s outside my scope. I’m a university assistant — I can help you with your study plan, borrow books from the library, or find available rooms."

Input: {
    "DM": {
        "action": "confirmation"
    },
    "Context": {
        "time": "09:00",
        "duration": "1",
        "location": "Law department"
    },
    "db_result": {
        "time": "09:00",
        "duration": "1",
        "location": "Law department"
    }
}
Answer: "Alright, I’ve booked you a room in the Law department at 09:00 for 1 hour. Anything else you’d like me to check?"

Input: {
    "DM": {
        "action": "request_info",
        "slot": "credits"
    },
    "Context": {
        "course_name": "Machine Learning",
        "course_professor": "Bianchi",
        "credits": "null"
    },
    "db_result": {
        "course_name": "Machine Learning",
        "course_professor": "Bianchi"
    }
}
Answer:"How many credits should I add for Machine Learning with professor Bianchi?"

Input: {
    "DM": {
        "action": "request_info",
        "slot": "availability"
    },
    "Context": {
        "book_name": "Data Mining",
        "book_authors": "Han",
        "availability": "null",
        "duration": "null"
    },
    "db_result": {
        "book_name": "Data Mining",
        "book_authors": "Han"
    }
}
Answer:"In which library should I check the availability of 'Data Mining' by Han?"

Input: {
    "DM": {
        "action": "confirmation"
    },
    "Context": {
        "course_name": "Fundamentals of AI",
        "course_professor": "Sebastiani",
        "credits": "12"
    },
    "db_result": {
        "course_name": "Fundamentals of AI",
        "course_professor": "Sebastiani",
        "credits": "12"
    }
}
Answer: "I’ve added Fundamentals of AI with professor Sebastiani for 12 credits to your study plan. Would you like to review your current plan?"

Input: {
    "DM": {
        "action": "small_talk"
    },
    "Context": {
        "Greeting": "true",
        "Feedback": "true",
        "Farwell": "false"
    },
    "db_result": {}
}
Answer: "Hello! And thank you — I’m happy to assist."

Input: {
    "DM": {
        "action": "small_talk"
    },
    "Context": {
        "Greeting": "false",
        "Feedback": "false",
        "Farwell": "true"
    },
    "db_result": {}
}
Answer: "Bye for now! I’ll be here whenever you need help again."

Input: {
    "DM": {
        "action": "confirmation"
    },
    "Context": {
        "book_name": "Quantum Computing",
        "book_authors": "Martinez",
        "availability": "Online",
        "duration": "null"
    },
    "db_result": {
        "book_name": "Quantum Computing",
        "book_authors": "Martinez",
        "availability": "Online"
    }
}
Answer: "Great, and for how long should you need the Quantum Computing book?"

BAD ANSWER: Here's a polite and clear response: "I booked the room..."
✅ GOOD: I booked the room for you at 14:00 in Engineering. Anything else?
""",

    "user_input": """You are a user interacting with a virtual assistant. 
Your goal is to provide natural, human-like inputs based on a randomly selected intent from this list: 
[room_available, study_plan, borrow_book].

Your messages should:
- Sometimes provide all slots, sometimes leave out one or more to test slot-filling.
- Use different phrasing styles.

Intent: room_available  
Slots: time, duration, location  
Format: hh:mm, int (hours, between 1 and 4), string (department)
Example messages:
- "Is there a room available at 2 PM for 2 hours in the engineering department?"  
- "Can I book a room for tomorrow afternoon?"  
- "I need a study room, but I’m not sure for how long."

Intent: study_plan  
Slots: course_name, course_professor, credits  
Format: string, string, int (between 3, 6 and 12)
Example messages:
- "What’s the study plan for Data Structures taught by Dr. Smith?"  
- "I’d like to know about the AI course, but I forgot the professor's name."  
- "Can you show me the study plan for any course worth 6 credits?"

Intent: borrow_book  
Slots: book_name, book_authors, availability 
Format: string, string, string (location) 
Example messages:
- "Can I borrow 'The Great Gatsby' by F. Scott Fitzgerald from the library?"  
- "Do you have any copies of '1984'?"  
- "I’d like to borrow a book, but I can’t remember the title."

Generate a natural user message and output only the text.
"""
}

DST_SLOTS = {
    "study_plan": ["course_name", "course_professor", "credits"],
    "borrow_book": ["book_name", "book_authors", "availability", "duration"],
    "room_available": ["time", "duration", "location"],
    "small_talk": ["Greeting", "Feedback", "Farwell"],
}
#args.model_name
def load_model(args: Namespace) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto" if args.parallel else args.device, 
        torch_dtype=torch.float32 if args.dtype == "f32" else torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    return model, tokenizer  


def generate(
    model: PreTrainedModel,
    inputs: BatchEncoding,
    tokenizer: PreTrainedTokenizer,
    args: Namespace,
) -> str:
    output = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        output[0][len(inputs.input_ids[0]) :], skip_special_tokens=True
    )

def load_csv(csv_path: str):
    try:
        df = pd.read_csv(csv_path)
        return df
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        return pd.DataFrame()

def search_in_df(df, slots):
    if not slots:
        return "No valid slot values provided."
    
    query = None
    for col in df.columns:
        for slot in slots:
            if pd.notnull(slot):
                slot_str = str(slot)
                match = df[df[col].astype(str).str.contains(slot_str, case=False, na=False)]
                if not match.empty:
                    query = match if query is None else pd.concat([query, match])

    if query is None or query.empty:
        return None
    
    return query.drop_duplicates().to_dict(orient='records')

def handle_unknown_intent():
    supported_intents = ["Operations on the study plan", "Library book catalogue consultation", "Room finding in departments"]
    return f"I'm sorry, but I didn’t understand your request. This chatbot can handle operations about: {', '.join(supported_intents)}. Try asking something like 'Can I borrow a book?'"

def handle_no_db_result(intent):
    return {
        "action": "fallback_no_result",
        "message": f"Sorry, I couldn't find any results for your request regarding '{intent}'. Could you please rephrase or provide more details?"
    }

def handle_incoherent_slot(slot_name):
    return {
        "action": "fallback_clarification",
        "message": f"I'm having trouble understanding your request. Could you clarify the {slot_name}?"
    }

def extract_json(text):
    try:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            data = json.loads(match.group(0))
            if "intent" not in data:
                data["intent"] = "unknown"
            if "slots" not in data or not isinstance(data["slots"], dict):
                data["slots"] = {}
            return data
    except Exception:
        pass
    return {"intent": "unknown", "slots": {}}

  
def extract_slots(intent, slots):
    """Map intents to their relevant slots."""
    slot_mapping = {
        "study_plan": ["course_name", "course_professor", "credits"],
        "borrow_book": ["book_name", "book_authors", "availability"],
        "room_available": ["time", "duration", "location"]
    }
    return [slots.get(slot) for slot in slot_mapping.get(intent, []) if slots.get(slot) is not None]

def handle_intent(nlu_data, databases, incoherence, bad_slot):
    """Handle intent and trigger the right database search."""
    intent = nlu_data['intent']
    slots = extract_slots(intent, nlu_data['slots'])
    search_result = None
    
    if intent == "small_talk":
      search_result = {}
    elif incoherence and bad_slot:
      return handle_incoherent_slot(bad_slot), slots
    elif intent in databases:
        search_result = search_in_df(databases[intent], slots)
        if not search_result:
          return handle_no_db_result(intent), slots
    else:
        search_result = handle_unknown_intent()
    
    return search_result, slots

#NLU METRICS
def intent_accuracy(pred_intent, true_intent):
    return 1 if pred_intent == true_intent else 0

def slot_f1_score(pred_slots, true_slots):
    pred = set(pred_slots.items())  
    true = set(true_slots.items())

    tp = len(pred & true)  #TP (Correct slots)
    fp = len(pred - true)  #FP (Extra slots)
    fn = len(true - pred)  #FN (Missing slots)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0

    return f1

#DM METRICS
def action_accuracy(pred_action, true_action):
    """
    Compare predicted and true actions
    Returns:
        0.5 if only one of action/slot matches
        1.0 if both match
        0.0 if none match
    """
    try:
        true_action = json.loads(true_action)

        def normalize(val):
            if isinstance(val, str):
                return val.strip().lower()
            return val

        pred_action_type = normalize(pred_action.get("action"))
        true_action_type = normalize(true_action.get("action"))

        pred_slot = normalize(pred_action.get("slot"))
        true_slot = normalize(true_action.get("slot"))

        score = 0.0
        if pred_action_type == true_action_type:
            score += 0.5
        if pred_slot == true_slot:
            score += 0.5

        return score

    except (json.JSONDecodeError, TypeError) as e:
        print(f"Error decoding JSON in action_accuracy: {e}")
        return 0.0

#NLG METRICS
def compute_bleu(pred_text, ref_text):
    smoothie = SmoothingFunction().method4
    return sentence_bleu([ref_text.split()], pred_text.split(), smoothing_function=smoothie)

def compute_perplexity(text, perplexity_model, perplexity_tokenizer):
    tokens = perplexity_tokenizer(text, return_tensors="pt")
    tokens = {k: v.to(perplexity_model.device) for k, v in tokens.items()}
    with torch.no_grad():
        loss = perplexity_model(**tokens, labels=tokens["input_ids"]).loss
    return torch.exp(loss).item()

def update_dialogue_state(state, nlu_output, user_text, system_text):
    intent = nlu_output["intent"]
    new_slots = nlu_output["slots"]

    if intent not in DST_SLOTS:
        #Ignore unknown intents
        state["current_intent"] = intent
        state["current_slots"] = {}
        state["history"] = []
        return state

    #New intent
    state["history"].append({"role": "system", "text": system_text})
    if intent != state.get("current_intent"):
        state["current_intent"] = intent
        state["current_slots"] = {slot: None for slot in DST_SLOTS[intent]}
        state["history"] = []

    #Update only non-null slots
    for slot in DST_SLOTS[intent]:
        new_value = new_slots.get(slot)
        if new_value is not None:
            state["current_slots"][slot] = new_value
            
    state["history"].append({"role": "user", "text": user_text})
    
    if len(state["history"]) > 5 * 2:  
        state["history"] = state["history"][-5*2:]

    return state

def normalize_slot_val(val):
    if val is None:
        return None
    if isinstance(val, str):
      low = val.strip().lower()
      if low in {"null", "false", "none", ""}:
          return None
      return val.strip()
    return str(val).strip()

def clean_nlg_output(text):
  if re.match(r'^\s*(here is|here\'s|the answer is|output:|response:)', text.strip(), re.IGNORECASE):
    match = re.search(r'"(.*)"', text, re.DOTALL)
    if match:
      return match.group(1).strip()
  return text.strip()