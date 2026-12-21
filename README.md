# OCR engine

[**Open website**](https://rameshwor34.github.io/OCR-Engine/)

The OCR service separates image preparation from recognition. A cleaner-looking page can lose faint strokes, especially in handwriting and mathematical symbols.

## Evaluation

1. Collect permission-cleared printed and handwritten pages. Transcribe a reference and mark ambiguous symbols.
2. Run the same recognizer with raw and preprocessed images. Fix resolution, language and device.
3. Report character error rate, missing lines and time per page. Inspect differences around minus signs and decimal points.

A page-level average can hide a critical digit error. Use a separate numeric transcription check.
