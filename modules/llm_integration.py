import os
import requests
import re
from dotenv import load_dotenv

load_dotenv()
API_URL = "https://api.openrouter.ai/v1/chat/completions"
API_KEY = os.getenv('OPENROUTER_API_KEY')
MODEL = os.getenv('OPENROUTER_MODEL', 'gpt-4o-mini')
USE_FALLBACK = os.getenv('USE_FALLBACK_MODE', 'false').lower() == 'true'

def build_prompt(system_prompt, context_chunks, user_query):
    context_text = "\n---\n".join(context_chunks)
    prompt = f"{system_prompt}\n\nContext:\n{context_text}\n\nUser query:\n{user_query}"
    return prompt

def _tokenize(text):
    return [token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 2]

def _score_chunk(query_tokens, chunk):
    chunk_tokens = set(_tokenize(chunk))
    if not query_tokens or not chunk_tokens:
        return 0
    overlap = query_tokens & chunk_tokens
    return len(overlap)

def _select_relevant_chunks(context_chunks, user_query, limit=3):
    if isinstance(context_chunks, str):
        context_chunks = [context_chunks]
    if not context_chunks:
        return []
    query_tokens = set(_tokenize(user_query))
    ranked = sorted(
        context_chunks,
        key=lambda chunk: (_score_chunk(query_tokens, chunk), len(chunk)),
        reverse=True,
    )
    selected = []
    for chunk in ranked:
        if chunk and chunk not in selected:
            selected.append(chunk)
        if len(selected) >= limit:
            break
    return selected

def _truncate_text(text, max_chars=900):
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(' ', 1)[0] + '...'

def generate_fallback_response(context_chunks, user_query):
    """Generate an intelligent response using only the provided context (no LLM)"""
    query_lower = user_query.lower()
    
    if not context_chunks:
        return "📊 No data available yet. Please upload a file (CSV, Excel, JSON, PDF, Word, TXT) to start analyzing."
    
    # Convert context_chunks to list if it's a string
    if isinstance(context_chunks, str):
        chunks = [context_chunks]
    else:
        chunks = context_chunks if isinstance(context_chunks, list) else [str(context_chunks)]
    
    relevant_chunks = _select_relevant_chunks(chunks, user_query, limit=4)
    if not relevant_chunks:
        relevant_chunks = chunks[:4]

    context_text = "\n".join(relevant_chunks)
    context_lower = context_text.lower()

    is_document_context = 'document context' in context_lower
    is_dataset_context = 'dataset context' in context_lower
    
    response = ""
    
    # Determine response based on query type
    def build_structured_response(title, body, closing):
        direct_answer = _truncate_text(body, 500)
        key_point_one = _truncate_text(body, 180).replace("\n", " ")
        key_point_two = _truncate_text(context_text, 220).replace("\n", " ")
        return (
            f"{title}\n\n"
            f"**Direct answer:**\n{direct_answer}\n\n"
            f"**Key points:**\n- {key_point_one}\n"
            f"- {key_point_two}\n\n"
            f"**Conclusion:**\n{closing}"
        )

    if is_document_context and not is_dataset_context:
        response = build_structured_response(
            "📄 **Explanation from your document:**",
            context_text.replace("DOCUMENT CONTEXT", "").strip(),
            "This answer is based on the document content I could extract. If you want, I can also summarize it section by section."
        )
        response += "\n\n✅ *Offline Mode: Document context shown. Internet connection enables deeper AI analysis.*"

    elif is_dataset_context and not is_document_context:
        response = build_structured_response(
            "📊 **Explanation from your data:**",
            context_text.replace("DATASET CONTEXT", "").strip(),
            "This answer is based on the available dataset summary. If you ask about specific columns, rows, or statistics, I can narrow it further."
        )
        response += "\n\n✅ *Offline Mode: Basic analysis. Internet connection enables AI-powered insights.*"

    elif any(word in query_lower for word in ['explain', 'what is', 'tell me', 'describe', 'about']):
        response = build_structured_response(
            "📖 **Explanation from your uploaded files:**",
            context_text,
            "This is a context-based explanation. If you ask a more specific question, I can focus on a section, activity, or column name."
        )
        response += "\n\n✅ *Offline Mode: Basic analysis. Internet connection enables AI-powered insights.*"
    
    elif any(word in query_lower for word in ['analyze', 'analysis', 'statistics', 'stats', 'summary', 'summarize']):
        response = build_structured_response(
            "📊 **Data Analysis & Summary:**",
            context_text,
            "The document or dataset appears to contain the above information. Ask about a specific section if you want a deeper breakdown."
        )
        response += "\n\n✅ *Offline Mode: Showing extracted context. AI analysis requires internet.*"
    
    elif any(word in query_lower for word in ['trend', 'pattern', 'anomaly', 'unusual', 'outlier']):
        response = build_structured_response(
            "🔍 **Pattern Detection from Context:**",
            context_text,
            "These are the most relevant pieces of evidence I found in the uploaded content."
        )
        response += "\n\n✅ *Offline Mode: Local context matching. Advanced analysis needs internet connection.*"
    
    elif any(word in query_lower for word in ['how', 'why', 'can', 'could', 'should']):
        response = build_structured_response(
            "💡 **Analysis based on available data:**",
            context_text,
            "This is the best reasoning I can give from the uploaded content alone. A more targeted question will produce a more precise answer."
        )
        response += "\n\n✅ *Offline Mode: Context-based response. Connect to internet for AI-powered analysis.*"
    
    else:
        response = build_structured_response(
            "📝 **Information from your files:**",
            context_text,
            "If you want, I can answer this in a more detailed, sectioned format next time."
        )
        response += "\n\n✅ *Offline Mode: Context matching active. Internet connection enables full AI capabilities.*"
    
    return response

def ask_openrouter(system_prompt, context_chunks, user_query, max_tokens=512, temperature=0.2):
    if not API_KEY:
        return {"answer": generate_fallback_response(context_chunks, user_query), "fallback": True, "mode": "offline"}
    
    # Use fallback if enabled or if context is available
    if USE_FALLBACK and context_chunks:
        return {"answer": generate_fallback_response(context_chunks, user_query), "fallback": True}
    
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_prompt(system_prompt, context_chunks, user_query)}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    
    try:
        resp = requests.post(API_URL, json=payload, headers=headers, timeout=10)
        if resp.status_code != 200:
            error_msg = resp.text
            if "Unauthorized" in error_msg or "invalid_api_key" in error_msg:
                return {"answer": "❌ Invalid API Key. Please check your OPENROUTER_API_KEY in .env", "error": error_msg}
            return {"answer": f"❌ API Error ({resp.status_code}). Using local analysis instead...\n\n{generate_fallback_response(context_chunks, user_query)}", "error": error_msg}
        
        data = resp.json()
        try:
            content = data['choices'][0]['message']['content']
        except Exception:
            content = str(data)
        return {"answer": content, "meta": data}
    
    except requests.exceptions.ConnectionError as e:
        # Fallback to local analysis if API unreachable
        fallback_response = generate_fallback_response(context_chunks, user_query)
        return {"answer": fallback_response, "connection_error": True}
    
    except requests.exceptions.Timeout:
        return {"answer": "❌ Request Timeout. Using local analysis instead...\n\n" + generate_fallback_response(context_chunks, user_query), "error": "timeout"}
    
    except Exception as e:
        fallback_response = generate_fallback_response(context_chunks, user_query)
        return {"answer": fallback_response, "error": str(e)}

def generate_response(prompt):
    """Backwards compatible wrapper - converts full prompt into context and query"""
    # Split prompt to extract context and question
    if "User query:" in prompt:
        parts = prompt.split("User query:")
        context = parts[0] if len(parts) > 0 else ""
        query = parts[1] if len(parts) > 1 else "Respond to the above"
    else:
        context = prompt[:500]
        query = prompt[500:]
    
    return ask_openrouter("You are an AI Data Analyst Assistant.", [context], query)

def retrieve_context(user_query, document_chunks=None, dataset_summary=None):
    """Simple context retrieval without vector DB"""
    context = []
    if dataset_summary:
        context.append(f"📊 DATASET:\n{dataset_summary}")
    if document_chunks:
        if isinstance(document_chunks, list):
            context.append(f"📄 DOCUMENTS:\n{' '.join(document_chunks[:3])}")
        else:
            context.append(f"📄 DOCUMENTS:\n{document_chunks}")
    return context
