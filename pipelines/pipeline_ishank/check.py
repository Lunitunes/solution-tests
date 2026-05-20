import json

with open('dataset/knowledge.json', encoding='utf-8') as f:
    data = json.load(f)

for e in data:
    if e.get('id', '').startswith('GM-AUTO'):
        print(f"\n{e['id']} | {e['category']}")
        print(f"raw: {e['raw_text'][:300]}")
        print(f"stmt: {e['standardized_statement']}")
        print(f"conf: {e['confidence_level']}")