import requests
r = requests.get(
    'https://openrouter.ai/api/v1/models',
    headers={'Authorization': 'Bearer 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'}
)
free = [m['id'] for m in r.json()['data'] if m.get('pricing',{}).get('prompt')=='0']
print('\n'.join(free))