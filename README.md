# PDF API Commands

## Upload a PDF

### Mac/Linux
```bash
curl -X POST -F "file=@progit.pdf" http://localhost:9000/upload
```


> **Note:** For better OCR results, please check out my Docling video tutorial.

## Ask Questions About a PDF

### Mac/Linux
```bash
curl -X POST \
  http://localhost:9000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Git?",
    "pdf_id": "pdf_progit.pdf",
    "chat_history": []
  }'
```


## Get a Specific PDF Chunk

### Mac/Linux
```bash
curl -X GET "http://localhost:9000/pdfs/pdf_progit.pdf/chunks/101"
```

