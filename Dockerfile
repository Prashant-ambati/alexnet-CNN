FROM python:3.9-slim

WORKDIR /app

COPY . /app/

RUN pip install --no-cache-dir -r requirements.txt

# Make sure the model is loaded at startup
RUN python -c "from app import load_model; load_model()"

# Create necessary directories
RUN mkdir -p static/uploads static/results results

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "app:app"]