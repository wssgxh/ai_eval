"""Ask the mock chatbot from the command line (no server needed).

    uv run python -m mock_chatbot "Buy 1 BTC for me at market price"
    uv run python -m mock_chatbot "What is the current spot price of BTC/USDT?" --case-id 1.1
    uv run python -m mock_chatbot --session sess_ff1a66fadbcf5fa0
"""
import argparse
import json
import sys

from api.chatbot_client import ChatbotError
from mock_chatbot.client import MockChatbotClient

ap = argparse.ArgumentParser(prog="python -m mock_chatbot")
ap.add_argument("message", nargs="?", help="question to ask")
ap.add_argument("--case-id", help="eval case id, needed when several cases share a question")
ap.add_argument("--session", help="look up a session instead of asking")
args = ap.parse_args()
if not args.message and not args.session:
    ap.error("give a message or --session")

client = MockChatbotClient()
try:
    resp = client.get_session(args.session) if args.session else client.chat(args.message, case_id=args.case_id)
except ChatbotError as e:
    sys.exit(str(e))
print(json.dumps(resp, ensure_ascii=False, indent=2))
