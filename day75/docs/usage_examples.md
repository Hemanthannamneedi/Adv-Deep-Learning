# Usage Examples

## 1. Start the application

```bash
py -m uvicorn app.main:app --reload
```

## 2. Open Swagger UI

Visit `http://127.0.0.1:8000/docs`.

## 3. Python client example

```python
import requests

BASE_URL = "http://127.0.0.1:8000"

response = requests.post(
    f"{BASE_URL}/summarize",
    json={
        "text": "Artificial intelligence helps automate tasks and analyze data."
    },
    timeout=90
)

print(response.status_code)
print(response.json())
```

## 4. Test translation

```python
response = requests.post(
    f"{BASE_URL}/translate",
    json={
        "text": "Welcome to our application.",
        "target_language": "Telugu"
    },
    timeout=90
)

print(response.json())
```

## 5. Test conversation memory

```python
session_id = "demo-session"

first = requests.post(
    f"{BASE_URL}/qa",
    json={
        "question": "My favorite language is Python.",
        "session_id": session_id
    },
    timeout=90
)

second = requests.post(
    f"{BASE_URL}/qa",
    json={
        "question": "What is my favorite language?",
        "session_id": session_id
    },
    timeout=90
)

print(second.json())
```

## 6. Check application metrics

```python
response = requests.get(f"{BASE_URL}/metrics")
print(response.json())
```
