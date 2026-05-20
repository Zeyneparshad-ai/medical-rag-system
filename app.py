import os
import re
import uuid
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'uploads'

os.makedirs('uploads', exist_ok=True)

current_document = {'chunks': [], 'index': None, 'filename': None}

print("Loading embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded!")

client = Groq(api_key=os.environ.get('GROQ_API_KEY'))

def extract_text_from_pdf(filepath):
    reader = PdfReader(filepath)
    all_text = []
    for page_num, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        if text:
            text = re.sub(r'\s+', ' ', text).strip()
            all_text.append({'page': page_num, 'text': text})
    return all_text

def chunk_text(text, page_num, chunk_size=800, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append({'page': page_num, 'text': chunk, 'chunk_id': len(chunks)})
        if end == len(text):
            break
        start = end - overlap
    return chunks

def process_document(filepath, filename):
    pages = extract_text_from_pdf(filepath)
    all_chunks = []
    for page in pages:
        chunks = chunk_text(page['text'], page['page'])
        all_chunks.extend(chunks)
    
    chunk_texts = [chunk['text'] for chunk in all_chunks]
    chunk_embeddings = embedding_model.encode(chunk_texts)
    
    dimension = chunk_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(chunk_embeddings.astype('float32'))
    
    current_document['chunks'] = all_chunks
    current_document['index'] = index
    current_document['filename'] = filename
    
    return len(all_chunks)

def find_relevant_chunks(question, top_k=6):
    if current_document['index'] is None:
        return []
    
    question_embedding = embedding_model.encode([question])
    scores, indices = current_document['index'].search(question_embedding.astype('float32'), top_k)
    
    relevant_chunks = []
    for i, idx in enumerate(indices[0]):
        if idx != -1 and idx < len(current_document['chunks']):
            relevant_chunks.append({
                'text': current_document['chunks'][idx]['text'],
                'page': current_document['chunks'][idx]['page'],
                'score': float(scores[0][i])
            })
    return relevant_chunks

def ask_question(question):
    relevant_chunks = find_relevant_chunks(question, top_k=6)
    
    if not relevant_chunks:
        return {'answer': 'Please upload a patient report first.', 'pages_cited': []}
    
    context = "\n\n".join([f"[Page {ch['page']}]: {ch['text']}" for ch in relevant_chunks])
    
    full_prompt = f"Based ONLY on these excerpts, answer: {question}\n\nEXCERPTS:\n{context}"
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": full_prompt}],
        temperature=0.7,
        max_tokens=600
    )
    
    answer = response.choices[0].message.content
    pages_used = sorted(set([chunk['page'] for chunk in relevant_chunks]))
    
    return {'answer': answer, 'pages_cited': pages_used}

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Medical RAG System</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; padding: 20px; }
        .container { max-width: 800px; margin: 0 auto; }
        .header { text-align: center; color: white; margin-bottom: 30px; }
        .card { background: white; border-radius: 15px; padding: 25px; margin-bottom: 20px; }
        .upload-area { border: 2px dashed #667eea; border-radius: 10px; padding: 40px; text-align: center; cursor: pointer; }
        .upload-area:hover { background: #f5f5f5; }
        .question-input { width: 100%; padding: 15px; border: 2px solid #e0e0e0; border-radius: 10px; margin: 10px 0; }
        button { background: #667eea; color: white; border: none; padding: 12px 30px; border-radius: 8px; cursor: pointer; }
        .answer-area { background: #f8f9fa; border-radius: 10px; padding: 20px; margin-top: 15px; display: none; }
        .loading { display: none; text-align: center; padding: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header"><h1>🏥 Medical Report RAG System</h1></div>
        <div class="card">
            <div class="upload-area" onclick="document.getElementById('fileInput').click()">
                <p>📁 Click to upload patient report (PDF)</p>
                <input type="file" id="fileInput" accept=".pdf" style="display:none">
            </div>
            <div id="status"></div>
        </div>
        <div class="card">
            <textarea class="question-input" id="question" rows="3" placeholder="Ask about the report..."></textarea>
            <button onclick="askQuestion()">Ask AI</button>
            <div class="loading" id="loading">Processing...</div>
            <div id="answerArea" class="answer-area">
                <div id="answer"></div>
                <div id="pages"></div>
            </div>
        </div>
    </div>
    <script>
        async function askQuestion() {
            const question = document.getElementById('question').value;
            if (!question) { alert('Enter a question'); return; }
            document.getElementById('loading').style.display = 'block';
            try {
                const response = await fetch('/ask', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: question })
                });
                const data = await response.json();
                document.getElementById('answer').innerHTML = data.answer;
                document.getElementById('pages').innerHTML = '📄 Pages: ' + data.pages_cited.join(', ');
                document.getElementById('answerArea').style.display = 'block';
            } catch(e) { alert('Error'); }
            finally { document.getElementById('loading').style.display = 'none'; }
        }
        document.getElementById('fileInput').onchange = async (e) => {
            const formData = new FormData();
            formData.append('file', e.target.files[0]);
            const status = document.getElementById('status');
            status.innerHTML = 'Uploading...';
            try {
                const response = await fetch('/upload', { method: 'POST', body: formData });
                const data = await response.json();
                if (data.success) status.innerHTML = '✅ ' + data.message;
                else status.innerHTML = '❌ ' + data.error;
            } catch(e) { status.innerHTML = '❌ Upload failed'; }
        };
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{uuid.uuid4().hex}_{filename}")
    file.save(filepath)
    try:
        num_chunks = process_document(filepath, filename)
        os.remove(filepath)
        return jsonify({'success': True, 'message': f'Processed {num_chunks} sections', 'filename': filename})
    except Exception as e:
        os.remove(filepath) if os.path.exists(filepath) else None
        return jsonify({'error': str(e)}), 500

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    question = data.get('question', '')
    if not question:
        return jsonify({'error': 'No question'}), 400
    if current_document['index'] is None:
        return jsonify({'error': 'Upload a document first'}), 400
    result = ask_question(question)
    return jsonify(result)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)