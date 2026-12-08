"""OCR for the scanned (image-only) PDFs of the corpus.

Two stages keep the pinned engine apart from the rest of the application:

1. Recognition (``runner``, ``preprocess``, ``tesseract``) runs only inside the pinned OCR
   container (``docker/ocr/Dockerfile``): it extracts each page image, preprocesses it, finds
   ruled tables and list marks, runs Tesseract, and writes one ``OcrTranscript`` per PDF with a
   fingerprint of its exact input, settings, model and runtime.
2. Layout and parsing (``layout``, ``app.ingestion.parsers.pdf_ocr_parser``) run anywhere: they
   read a transcript, reject it if stale, and build a ``ParsedDocument`` whose OCR blocks are
   ``recognized_only`` unless they match a reviewed reference transcription exactly.

``accuracy`` measures layout and recognition against reference transcriptions.
"""
