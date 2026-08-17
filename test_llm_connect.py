import os
from openai import OpenAI

# Load JETSTREAM_API_KEY from .env
key = None
with open('.env') as f:
    for line in f:
        if line.startswith('JETSTREAM_API_KEY'):
            key = line.strip().split('=', 1)[1]
            break

print('Key prefix:', key[:8])

client = OpenAI(base_url='https://llm.jetstream-cloud.org/gpt-oss-120b/v1', api_key=key)
resp = client.chat.completions.create(
    model='gpt-oss-120b',
    messages=[{'role': 'user', 'content': 'Reply: GPT_OSS_OK'}],
    max_tokens=10
)
print('Synthesis:', resp.choices[0].message.content)

client2 = OpenAI(base_url='https://llm.jetstream-cloud.org/llama-4-scout/v1', api_key=key)
resp2 = client2.chat.completions.create(
    model='llama-4-scout',
    messages=[{'role': 'user', 'content': 'Reply: LLAMA_OK'}],
    max_tokens=10
)
print('Router:', resp2.choices[0].message.content)
