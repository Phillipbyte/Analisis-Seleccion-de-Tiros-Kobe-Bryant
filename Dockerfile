FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY data.csv .

ENV PORT=7860
EXPOSE 7860

CMD sh -c "solara run app.py --host=0.0.0.0 --port=${PORT}"
