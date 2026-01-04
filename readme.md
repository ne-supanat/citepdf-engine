# Cite PDF - Engine

A Python tool for setup foundation for semantic search across PDF documents using vector embeddings. Extract text from PDFs, embed it using Google's Gemini API, and allow system to search semantically through Pinecone vector database.

## Installation

1. Clone or download the repository:

```bash
cd citepdf-engine
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root with your API credentials:

```env
GEMINI_KEY=your_gemini_api_key
PINECONE_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
PINECONE_INDEX_NAMESPACE=your_namespace
```

## Usage

### Adding documents

Add PDF files in `document` directory.

### Processing Documents

Run `python embedding_pdf.py`

## Frontend Integration

Go to [`citepdf-frontend`](https://github.com/ne-supanat/citepdf-frontend) repository for a complete PDF viewer frontend with related content query and scroll to features, using React.
