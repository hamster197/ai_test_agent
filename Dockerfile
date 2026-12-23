FROM python:3.11-slim

WORKDIR /app

# Копируем файл зависимостей и устанавливаем их
RUN pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# COPY ./req.txt .
# RUN pip install -r req.txt

# Копируем сам код приложения
COPY . .

# Открываем порт
EXPOSE 8000

# Команда для запуска сервера uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
