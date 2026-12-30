FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python","-m","trials"]

# Do this for ssh
#CMD ["sleep", "infinity"]
