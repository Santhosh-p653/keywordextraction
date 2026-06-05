FROM ghcr.io/santhosh-p653/ml:latest

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# spaCy model download (required at build time)
RUN python -m spacy download en_core_web_sm

COPY app.py .

EXPOSE 7860

CMD ["python", "app.py"]
