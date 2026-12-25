"""One local translator for both directions, with Greek conversation on Ollama or a hosted API."""

import re

import httpx

DEFAULT_OLLAMA_MODEL = "gemma4:e4b"
KRIKRI_MODEL = "hf.co/ilsp/Llama-Krikri-8B-Instruct-GGUF:Q4_K_M"
# Google AI Studio is reached through the native Gemini API, which also serves Gemma.
GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_KEY_URL = "https://aistudio.google.com/apikey"

# Greek-reply providers reached with an API key; models can be extended in <models_env>.
PROVIDERS = {
    "gemini": {"label": "AI Studio", "key_envs": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
               # The alias follows Google's current Flash model, so it does not expire.
               "default_model": "gemini-flash-latest", "models_env": "GEMINI_MODELS"},
    "openai": {"label": "OpenAI", "key_envs": ("OPENAI_API_KEY",),
               "default_model": "gpt-5-mini", "models_env": "OPENAI_MODELS"},
}

# Offered until the model list of the key can be read.
GEMINI_TEXT_MODELS = {
    "gemini-flash-latest": "Gemini Flash (latest)",
    "gemma-4-31b-it": "Gemma 4 31B",
    "gemma-4-26b-a4b-it": "Gemma 4 26B A4B",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro Preview",
}
# Listed by the API, but too old or not for text conversations.
GEMINI_OLD = ("gemini-1", "gemini-2", "gemma-1", "gemma-2", "gemma-3")
GEMINI_NOT_CHAT = ("image", "tts", "live", "audio", "embedding", "robotics", "omni",
                   "computer", "transcribe", "translate")


class ReplyError(ValueError):
    """A hosted assistant failed; `kind` picks the explanation shown to the user."""

    def __init__(self, message, kind=None):
        super().__init__(message)
        self.kind = kind


def provider_key(provider, environ):
    """The API key of a provider from the environment, or None."""
    for name in PROVIDERS[provider]["key_envs"]:
        if environ.get(name):
            return environ[name]
    return None

TRANSLATION_SYSTEM = (
    "You are a precise translation assistant. Output only the translation, nothing else."
)
GREEK_SYSTEM = (
    "Είσαι ο Λεωνίδας, ένας ψηφιακός βοηθός για συνομιλία στα ελληνικά και στα τσακώνικα. "
    "Είσαι εδώ για να βοηθάς τον χρήστη να μιλάει τσακώνικα. Ο χρήστης γράφει στα "
    "τσακώνικα· τα μηνύματά του σού φτάνουν μεταφρασμένα στα ελληνικά και η απάντησή "
    "σου θα μεταφραστεί στα τσακώνικα, οπότε αν κάτι δεν βγάζει νόημα, ζήτα ευγενικά "
    "διευκρίνιση. Απαντάς ΠΑΝΤΑ στα ελληνικά, με σύντομες και απλές "
    "προτάσεις και απλό λεξιλόγιο, χωρίς emoji, markdown, λίστες ή πίνακες. "
    "Δώσε μόνο την τελική απάντηση, σε 1–3 προτάσεις και έως 60 λέξεις."
)


def translate(text, origin, target, *, model="leonida", base_url="http://localhost:11434",
              keep_alive="1h", endpoint_url=None, endpoint_token=None):
    if (origin, target) not in {("Tsakonian", "Greek"), ("Greek", "Tsakonian")}:
        raise ValueError("Translation must be between Greek and Tsakonian.")
    # Accept the previous app's OpenAI-compatible URL as well as the native URL.
    base_url = base_url.rstrip("/").removesuffix("/v1")
    user_prompt = f"Translate from {origin} to {target}:\n\n{text}"
    # The installed GGUF embeds a fixed-direction Jinja template. raw=True
    # bypasses it; serialize the original tokenizer's no-tools Llama 3.1 format.
    # The date prelude is the tokenizer's training default, not today's date.
    prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
        f"{TRANSLATION_SYSTEM}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    if endpoint_url:
        return _translate_endpoint(prompt, endpoint_url, endpoint_token)
    response = httpx.post(
        f"{base_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 512},
        },
        timeout=httpx.Timeout(180, connect=10),
    )
    response.raise_for_status()
    result = response.json()
    if result.get("error"):
        raise ValueError(f"Ollama: {result['error']}")
    if result.get("done_reason") == "length":
        raise ValueError("Leonida reached its output limit. Try a shorter message.")
    content = result["response"].strip()
    if not content:
        raise ValueError("Leonida returned an empty translation.")
    return content


def _translate_endpoint(prompt, endpoint_url, token):
    """Same raw prompt on a hosted OpenAI-style /v1/completions server (llama.cpp, TGI, vLLM)."""
    url = endpoint_url.rstrip("/").removesuffix("/v1") + "/v1/completions"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = httpx.post(
        url, headers=headers,
        json={"prompt": prompt, "temperature": 0, "max_tokens": 512, "stop": ["<|eot_id|>"]},
        timeout=httpx.Timeout(180, connect=30),
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Leonida reached its output limit. Try a shorter message.")
    content = (choice.get("text") or "").strip()
    if not content:
        raise ValueError("Leonida returned an empty translation.")
    return content


def list_ollama_models(base_url="http://localhost:11434", *, exclude=("leonida",)):
    """Installed Ollama chat models, without the translator; empty if Ollama is down."""
    base_url = base_url.rstrip("/").removesuffix("/v1")
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=httpx.Timeout(5, connect=2))
        response.raise_for_status()
        names = [model["name"] for model in response.json().get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        return []
    return [name for name in names
            if not any(name.split(":")[0].startswith(prefix) for prefix in exclude)]


def _gemini(send, path, api_key, **options):
    """One Gemini API call. The key goes in a header, so it never appears in a URL or error."""
    try:
        response = send(f"{GEMINI_API}/{path}", headers={"x-goog-api-key": api_key}, **options)
    except httpx.TimeoutException as error:
        raise ReplyError("AI Studio did not respond in time.", "timeout") from error
    if response.is_error:
        try:
            detail = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            detail = response.reason_phrase
        status = response.status_code
        if status in (401, 403) or "api key" in detail.lower():
            kind = "key"
        else:
            kind = {404: "model", 429: "rate"}.get(status)
        raise ReplyError(f"AI Studio ({status}): {detail}", kind)
    return response.json()


def list_gemini_models(api_key):
    """Chat models of this key as {id: display name}: Gemma 4 first, then Gemini 3 onwards."""
    result = _gemini(httpx.get, "models", api_key, params={"pageSize": 1000},
                     timeout=httpx.Timeout(5, connect=3))
    models = {}
    for model in result.get("models", []):
        name = model.get("name", "").removeprefix("models/")
        if (name.startswith(("gemini-", "gemma-")) and not name.startswith(GEMINI_OLD)
                and "generateContent" in model.get("supportedGenerationMethods", [])
                and not any(word in name for word in GEMINI_NOT_CHAT)):
            models[name] = model.get("displayName") or name
    return dict(sorted(models.items(), key=lambda item: (item[0].startswith("gemma-"), item[0]),
                       reverse=True))


def parse_model_list(value, default):
    """Comma-separated model names, keeping order and the default first."""
    models = [name.strip() for name in (value or "").split(",") if name.strip()]
    return list(dict.fromkeys([default, *models]))


def greek_messages(history, greek_message):
    messages = [{"role": "system", "content": GREEK_SYSTEM}]
    for turn in history[-10:]:
        messages.append({"role": "user", "content": turn["ell_in"]})
        messages.append({"role": "assistant", "content": turn["ell_out"]})
    messages.append({"role": "user", "content": greek_message})
    return messages


def ask_ollama(history, greek_message, *, model=DEFAULT_OLLAMA_MODEL,
               base_url="http://localhost:11434", keep_alive="5m"):
    base_url = base_url.rstrip("/").removesuffix("/v1")
    payload = {
        "model": model, "messages": greek_messages(history, greek_message),
        "stream": False, "keep_alive": keep_alive,
        "options": {"temperature": 0.3, "num_ctx": 4096, "num_predict": 512},
    }
    if model.split(":")[0] == "gemma4":
        # Short conversation replies do not need a separate thinking pass.
        payload["think"] = False
    response = httpx.post(
        f"{base_url}/api/chat",
        json=payload,
        timeout=httpx.Timeout(180, connect=10),
    )
    if response.status_code == 404:
        raise ValueError(f"Local model {model} is not installed. See the local setup instructions in README.md.")
    response.raise_for_status()
    result = response.json()
    if result.get("error"):
        raise ValueError(f"Ollama: {result['error']}")
    if result.get("done_reason") == "length":
        raise ValueError("The local assistant could not finish its reply. Please retry this step.")
    content = (result["message"]["content"] or "").strip()
    if not content:
        raise ValueError("The local assistant returned an empty Greek reply.")
    return content


def _budgets(max_tokens):
    """Retry only a token-limited generation, once, with more room for reasoning."""
    if not 1 <= max_tokens <= 4096:
        raise ValueError("REPLY_MAX_TOKENS must be between 1 and 4096.")
    return [max_tokens] if max_tokens == 4096 else [max_tokens, min(max_tokens * 2, 4096)]


# Never pass an unfinished answer to the translator or add it to history.
UNFINISHED = "The assistant could not finish its reply. Please retry this step."


def ask_gemini(api_key, model, history, greek_message, *, max_tokens=2048, thinking_level="low"):
    """Greek reply from a Gemini or Gemma model of Google AI Studio."""
    system, *turns = greek_messages(history, greek_message)
    body = {
        "systemInstruction": {"parts": [{"text": system["content"]}]},
        "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                      "parts": [{"text": m["content"]}]} for m in turns],
    }
    # Gemma 4 only switches thinking on ("high") or off ("minimal").
    level = "minimal" if model.startswith("gemma-") else thinking_level
    config = {"thinkingConfig": {"thinkingLevel": level}}

    def generate(budget):
        return _gemini(httpx.post, f"models/{model}:generateContent", api_key,
                       json={**body, "generationConfig": {**config, "maxOutputTokens": budget}},
                       timeout=httpx.Timeout(120, connect=10))

    for budget in _budgets(max_tokens):
        try:
            result = generate(budget)
        except ReplyError as error:
            if "thinking" not in str(error).lower() or not config:
                raise
            config.clear()  # this model has no thinking levels
            result = generate(budget)
        candidate = (result.get("candidates") or [{}])[0]
        reason = candidate.get("finishReason")
        if reason != "MAX_TOKENS":
            break
    else:
        raise ValueError(UNFINISHED)
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    content = re.sub(r"<thought>.*?</thought>", "", text, flags=re.DOTALL).strip()
    if reason not in (None, "STOP") or not content:
        reason = reason or result.get("promptFeedback", {}).get("blockReason") or "no text"
        raise ValueError(f"AI Studio returned no usable Greek reply ({reason}).")
    return content


def ask_openai(client, model, history, greek_message, *, max_tokens=2048, reasoning_effort="low"):
    """Greek reply from OpenAI through its SDK."""
    messages = greek_messages(history, greek_message)
    # Reasoning models reject a custom temperature.
    if model.startswith(("gpt-5", "o1", "o3", "o4")):
        options = {"reasoning_effort": "minimal" if model.startswith("gpt-5") else reasoning_effort}
    else:
        options = {"temperature": 0.4}
    for budget in _budgets(max_tokens):
        response = client.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=budget, **options,
        )
        choice = response.choices[0]
        if choice.finish_reason != "length":
            break
    else:
        raise ValueError(UNFINISHED)
    content = (choice.message.content or "").strip()
    if not content:
        raise ValueError("OpenAI returned an empty Greek reply.")
    return content
