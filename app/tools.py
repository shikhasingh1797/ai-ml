import json
import re
from datetime import date
from uuid import uuid4

from filelock import FileLock

from .config import DATA, TODAY
from .memory import current

QUESTIONS = {
    "unused": "Is the item unused?",
    "packaging": "Do you have the original packaging?",
    "tags": "Are the tags still attached?",
}


def get_order_details(order_id: str) -> dict | None:
    """Look up a ShopEasy order by ID."""
    if not re.fullmatch(r"ORD\d+", order_id.upper()):
        return None
    orders = json.loads((DATA / "orders.json").read_text(encoding="utf8"))
    return next((o for o in orders if o["order_id"] == order_id.upper()), None)


def eligibility(order, conditions):
    if order["status"] == "cancelled":
        return "Cancelled orders cannot be returned.", ""
    if order["status"] == "shipped":
        return "This order has shipped but has not been delivered yet.", ""
    if order["status"] != "delivered" or not order.get("delivered_on"):
        return "Delivery has not been confirmed.", ""
    days = (TODAY - date.fromisoformat(order["delivered_on"])).days
    if days < 0:
        return "The delivery date is in the future.", ""
    category = order["category"]
    if category == "accessories":
        if order["price"] < 500:
            return "Accessories below ₹500 are non-returnable.", ""
        return "", ""
    if category not in ("electronics", "clothing", "footwear"):
        return "This category needs a manual review.", ""
    limit = 7 if category == "electronics" else 15
    if days > limit:
        return f"Delivered {days} days ago, outside the {limit}-day return window.", ""
    required = ["unused", "packaging"] if limit == 7 else ["tags"]
    errors = {
        "unused": "Electronics must be unused.",
        "packaging": "Original packaging is required.",
        "tags": "Tags must be attached.",
    }
    for key in required:
        if conditions.get(key) is False:
            return errors[key], ""
    for key in required:
        if conditions.get(key) is not True:
            return QUESTIONS[key], key
    return "", ""


def create_return_request(order_id: str, reason: str) -> str:
    """Submit a return after verifying the customer's condition statements."""
    order = get_order_details(order_id)
    if not order:
        return "Order not found."
    session = current.get(None)
    facts = session.conditions if session and session.order_id == order["order_id"] else {}
    problem, _ = eligibility(order, facts)
    if problem:
        return problem
    if not reason.strip():
        return "What is the reason for your return?"
    path = DATA / "returns.json"
    with FileLock(str(path) + ".lock", timeout=5):
        records = json.loads(path.read_text(encoding="utf8"))
        for record in records:
            if record["order_id"] == order["order_id"]:
                return f"Return already requested ({record['request_id']})."
        request_id = "RET-" + uuid4().hex
        records.append(dict(request_id=request_id, order_id=order["order_id"],
                            reason=reason.strip(), created_on=TODAY.isoformat(), conditions=facts))
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(records, indent=2), encoding="utf8")
        temp.replace(path)
    return f"Return {request_id} created for {order['order_id']}."
