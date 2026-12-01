FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY bridge.py bot.py nori_media.py nori_skills.py run.py site_files.py telegram_common.py tg_send.py ./

CMD ["python", "-u", "run.py"]
