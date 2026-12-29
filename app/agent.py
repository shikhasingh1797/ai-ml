import logging
import re
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import config, tools
from .memory import current
from .rag import policies


class Turn(TypedDict, total=False):
    message: str
    action: str
    topic: str
    order: dict
    answer: str
    tools_used: list[str]
    sources_used: list[str]


@lru_cache
def client():
    from google import genai
    return genai.Client(api_key=config.KEY, http_options={"timeout": 6000})


def gemini(prompt, functions=False):
    if not config.KEY:
        return ""
    try:
        options = {"temperature": 0}
        if functions:
            declarations = [
                {"name": name, "description": description}
                for name, description in {
                    "get_order_details": "Check a customer's order or status",
                    "create_return_request": "Start or continue a requested return",
                    "return_policy": "Explain returns or refunds",
                    "shipping_policy": "Explain shipping terms",
                    "warranty_policy": "Check warranty coverage",
                    "decline": "Unrelated to ShopEasy support",
                }.items()
            ]
            options["tools"] = [{"function_declarations": declarations}]
            options["automatic_function_calling"] = {"disable": True}
        result = client().models.generate_content(
            model=config.MODEL, contents=prompt, config=options)
        if functions:
            return result.function_calls[0].name if result.function_calls else ""
        return (result.text or "").strip()
    except Exception:
        logging.warning("Gemini unavailable. Using local support logic.")
        return ""


def route(state):
    session = current.get()
    text = state["message"].lower().strip()
    ids = set(re.findall(r"\bord[\s-]*([0-9]+)\b", text))
    if re.search(r"\bord-?(?!er\w*\b)\w+\b", text) and not ids:
        session.order_id = session.reason = session.waiting = ""
        session.conditions.clear()
        return {"answer": "Order not found"}
    if len(ids) > 1:
        return {"answer": "Please ask about one order at a time."}
    if ids:
        order_id = "ORD" + next(iter(ids))
        if session.order_id and order_id != session.order_id:
            session.pending = False
            session.conditions.clear()
            session.reason = session.waiting = session.topic = ""
        session.order_id = order_id
    if session.pending and re.search(r"\b(cancel|stop|never mind|nevermind)\b", text):
        session.pending = False
        session.waiting = session.reason = ""
        session.conditions.clear()
        return {"answer": "I stopped the return process."}

    proposal = gemini(
        f"Select one support function. Order known: {bool(session.order_id)}. "
        f"Pending return: {session.pending}. Previous policy: {session.topic}. "
        f"Customer message: {text}", True)
    topic = ""
    if re.search(r"warrant|coverage|covered|(?:water|physical) damage", text):
        topic = "warranty"
    elif re.search(r"shipping|delivery (time|cost|charge|policy)|ship abroad|postage|"
                   r"(standard|express) delivery", text):
        topic = "shipping"
    elif re.search(r"\b(refunds?|returns?|returnable)\b", text):
        topic = "return"
    elif session.topic and re.match(r"(what about|how about|and |does that)", text) and not session.pending:
        topic = session.topic

    wants_return = bool(re.search(
        r"\breturn\b.*\b(ord|order|it|this|them|my|these)|\breturn\s*ord\d|"
        r"\b(want|need|like|can i|please|initiate|request|start|eligible).{0,35}\breturn\b|"
        r"\breturnable\b", text))
    lookup = bool(ids or re.search(r"\border\b|track|where is it|status|when will it", text))
    if re.search(r"\b(don't|do not|never)\s+(?:want to )?return\b", text):
        session.pending = False
        session.conditions.clear()
        session.reason = session.waiting = ""
        return {"answer": "No return will be submitted."}
    if not topic and not session.pending and proposal in (
        "shipping_policy", "warranty_policy", "return_policy"
    ):
        topic = proposal.split("_")[0]
    if session.pending and not topic and not lookup and (
        "?" in text or re.search(r"\b(cricket|weather|sports|football|news)\b", text)
    ):
        return {"answer": "I can only help with ShopEasy support. Your return is still pending."}
    if not ids and re.search(r"\b(electronics|clothing|footwear|accessories)\b", text):
        wants_return = False
    if topic and not (topic == "return" and wants_return and "policy" not in text):
        action = "policy"
    elif wants_return or (session.pending and (ids or not lookup) and "?" not in text):
        action, topic = "return", "return"
    elif lookup or proposal == "get_order_details":
        action = "lookup"
    elif proposal == "create_return_request":
        return {"answer": "Would you like to return an item? Please say 'return' with its order ID."}
    else:
        return {"answer": "I can only help with ShopEasy orders, returns, shipping and warranties."}
    if topic:
        session.topic = topic
    if action == "return":
        session.pending = True
        reason = re.search(r"(?:,\s*|because |reason[: ]+|due to )(.+)", text)
        if reason and reason[1] != "please":
            session.reason = reason[1]
    return {"action": action, "topic": topic}


def lookup(state):
    order_id = current.get().order_id
    if not order_id:
        return {"answer": "Please provide your order ID."}
    order = tools.get_order_details(order_id)
    result = {"tools_used": ["get_order_details"], "order": order}
    if not order:
        session = current.get()
        session.order_id = session.reason = session.waiting = ""
        session.conditions.clear()
        result["answer"] = "Order not found"
    elif state["action"] == "lookup":
        details = f"{order_id} — {order['customer']}, {order['product']} (₹{order['price']})."
        if order["status"] == "shipped":
            details += (f" Shipped via {order['carrier']}."
                        f" Expected delivery on {order['expected_delivery']}.")
        elif order.get("delivered_on"):
            details += f" Delivered on {order['delivered_on']}."
        else:
            details += f" Status is {order['status']}."
        result["answer"] = details
    return result


def read_conditions(session, message):
    text = message.lower().strip(" .!")
    text = text.replace("’", "'")
    if re.search(r"\b(maybe|unsure|not sure|might|uncertain)\b", text):
        return
    if session.waiting == "reason" and not re.search(r"\breturn\b|^ord\d|^(yes|no)$", text):
        session.reason = message.strip()
    elif session.waiting in tools.QUESTIONS and text in ("yes", "no", "yes i do", "yes it is", "no i don't"):
        session.conditions[session.waiting] = text.startswith("yes")
    patterns = {
        "unused": (r"\bunused\b|never used|not used", r"not unused|(?<!never )(?<!not )\bused\b"),
        "packaging": (
            r"(?:have|with|in|kept|got) (?:the |its )?original (?:packaging|box)|"
            r"original packaging (?:is )?(?:available|intact)",
            r"\b(?:without|don't have|do not have|lost|no|not in|missing|discarded)\b.{0,22}(?:packaging|box)|"
            r"(?:packaging|box) (?:is )?(?:missing|lost|unavailable)",
        ),
        "tags": (r"tags? (?:are |is )?(?:still )?attached",
                 r"removed|detached|no tags|tags?.*(?:missing|not attached|aren't attached)"),
    }
    for key, (positive, negative) in patterns.items():
        if re.search(negative, text):
            session.conditions[key] = False
        elif re.search(positive, text) and not re.search(r"maybe|unsure|not sure|if |might|\?", text):
            session.conditions[key] = True


def handle_return(state):
    session = current.get()
    read_conditions(session, state["message"])
    problem, session.waiting = tools.eligibility(state["order"], session.conditions)
    if problem:
        session.pending = bool(session.waiting)
        if not session.pending:
            session.reason = ""
            session.conditions.clear()
        return problem
    if not session.reason:
        session.waiting = "reason"
        return "What is the reason for your return?"
    state["tools_used"].append("create_return_request")
    result = tools.create_return_request(session.order_id, session.reason)
    session.pending = False
    session.reason = session.waiting = ""
    session.conditions.clear()
    return result


def retrieve(state):
    topic = state["topic"]
    order = state.get("order") or {}
    query = state["message"] + " " + order.get("category", "")
    passages = policies.search(topic, query)
    source = f"{topic}_policy.md"
    used = state["tools_used"] + ["search_policy"]
    if not passages:
        answer = "I couldn't verify these terms."
    elif state["action"] == "return":
        state["tools_used"] = used
        answer = handle_return(state)
    else:
        context = "\n".join(passages)
        response = gemini("Answer by copying the relevant complete passages verbatim. "
                          f"Question: {query}\nPassages:\n{context}")
        selected = response.splitlines()
        answer = response if selected and all(line in passages for line in selected) else context
    if order:
        answer = f"{order['order_id']} ({order['product']}): {answer}"
    return {"answer": f"{answer} Source: {source}", "sources_used": [source], "tools_used": used}


def next_step(state):
    if state.get("answer"):
        return END
    if state["action"] == "policy":
        explicit = re.search(r"\bord[\s-]*\d+", state["message"], re.I)
        reference = re.search(r"\b(my order|it|this item|my item)\b", state["message"], re.I)
        if not explicit and not (current.get().order_id and reference):
            return "retrieve"
    return "lookup"


graph = StateGraph(Turn)
graph.add_node("route", route)
graph.add_node("lookup", lookup)
graph.add_node("retrieve", retrieve)
graph.add_edge(START, "route")
graph.add_conditional_edges("route", next_step)
graph.add_conditional_edges("lookup", lambda s: END if s.get("answer") else "retrieve")
graph.add_edge("retrieve", END)
agent = graph.compile()
